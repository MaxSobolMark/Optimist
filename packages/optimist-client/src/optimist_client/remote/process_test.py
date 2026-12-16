import os
import pathlib
import shlex
import stat
import time

import pytest

from optimist_client.remote import hosts
from optimist_client.remote import process


def _write_local_ssh_stub(tmp_path, fake_remote_home):
    """Writes a stub `ssh` that runs the remote command locally via `bash -c`, with `HOME`
    pointed at `fake_remote_home` so `~`-relative paths in the generated remote scripts resolve
    under a throwaway directory instead of the real home directory.

    `hosts.build_ssh_argv` always appends the remote command as the final argv entry, so `${!#}`
    (bash's indirect expansion of the last positional parameter) recovers it regardless of how
    many `-p`/`-o`/`-i` flags precede it.
    """
    stub_path = tmp_path / "local_ssh_stub.sh"
    stub_path.write_text(
        '#!/bin/bash\nexport HOME={}\nexec bash -c "${{!#}}"\n'.format(shlex.quote(str(fake_remote_home)))
    )
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(stub_path)


@pytest.fixture
def local_host(tmp_path):
    fake_remote_home = tmp_path / "fake_remote_home"
    fake_remote_home.mkdir()
    stub = _write_local_ssh_stub(tmp_path, fake_remote_home)
    host = hosts.SshHost(address="doesnotmatter", ssh_executable=stub)
    return host, fake_remote_home


@pytest.fixture
def unreachable_host(tmp_path):
    """A host whose `ssh` fails the way an unreachable or unauthenticated host does: rc 255, no command run."""
    stub_path = tmp_path / "unreachable_ssh_stub.sh"
    stub_path.write_text(
        "#!/bin/sh\necho 'ssh: connect to host doesnotmatter port 22: Connection timed out' >&2\nexit 255\n"
    )
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return hosts.SshHost(address="doesnotmatter", ssh_executable=str(stub_path))


def _wait_until(predicate, timeout_s=5.0, poll_interval_s=0.05):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_interval_s)
    return predicate()


class TestStartRemoteProcess:
    def test_default_paths_resolve_under_fake_home(self, local_host):
        host, fake_remote_home = local_host
        process.start_remote_process(host, "server", command="sleep 30", workdir=str(fake_remote_home))

        pid_path = fake_remote_home / ".optimist_remote" / "run" / "server.pid"
        log_path = fake_remote_home / ".optimist_remote" / "logs" / "server.log"
        assert _wait_until(pid_path.exists)
        assert log_path.exists()

        process.stop_remote_process(host, "server")

    def test_raises_if_pidfile_already_exists(self, local_host):
        host, fake_remote_home = local_host
        process.start_remote_process(host, "server", command="sleep 30", workdir=str(fake_remote_home))

        with pytest.raises(hosts.RemoteCommandError, match="pidfile already exists"):
            process.start_remote_process(host, "server", command="sleep 30", workdir=str(fake_remote_home))

        process.stop_remote_process(host, "server")

    def test_tilde_relative_path_with_a_space_resolves_under_fake_home(self, local_host):
        # A `~/...` path whose remainder needs shell quoting (a space here) must resolve under $HOME: `~'/dir with
        # space'` is not a valid tilde expansion in bash and would create a literal directory named `~` in the shell's
        # cwd. `_quote_remote_path` rewrites `~/...` to `"$HOME"/...`, which expands whatever quoting the remainder
        # needs.
        host, fake_remote_home = local_host
        pid_file = "~/dir with space/server.pid"
        log_file = "~/dir with space/server.log"
        cwd_before = pathlib.Path.cwd()

        process.start_remote_process(
            host,
            "server",
            command="sleep 30",
            workdir=str(fake_remote_home),
            pid_file=pid_file,
            log_file=log_file,
        )
        try:
            pid_path = fake_remote_home / "dir with space" / "server.pid"
            log_path = fake_remote_home / "dir with space" / "server.log"
            assert _wait_until(pid_path.exists)
            assert log_path.exists()
            assert not (cwd_before / "~").exists()
        finally:
            process.stop_remote_process(host, "server", pid_file=pid_file)

    def test_a_bare_filename_for_the_pidfile_and_log_launches_in_the_working_directory(
        self, local_host, tmp_path, monkeypatch
    ):
        host, fake_remote_home = local_host
        working_directory = tmp_path / "launch_directory"
        working_directory.mkdir()
        monkeypatch.chdir(working_directory)

        process.start_remote_process(
            host,
            "server",
            command="sleep 30",
            workdir=str(fake_remote_home),
            pid_file="server.pid",
            log_file="server.log",
        )
        try:
            assert _wait_until((working_directory / "server.pid").is_file)
            assert (working_directory / "server.log").is_file()
            assert process.is_alive(host, "server", pid_file="server.pid")
        finally:
            process.stop_remote_process(host, "server", pid_file="server.pid")


class TestFullLifecycle:
    def test_start_is_alive_stop_kills_the_whole_group(self, local_host):
        host, fake_remote_home = local_host
        child_pid_path = fake_remote_home / "child.pid"
        # The main process backgrounds a child and then waits on it, so both share the same
        # session/process group (via `setsid`) even though the child was spawned after launch —
        # proving `stop_remote_process`'s group kill reaches descendants, not just the pid it
        # recorded.
        command = "sleep 60 & echo $! > {child_pid_file}; wait".format(child_pid_file=shlex.quote(str(child_pid_path)))
        process.start_remote_process(host, "server", command=command, workdir=str(fake_remote_home))

        assert _wait_until(lambda: process.is_alive(host, "server"))
        assert _wait_until(child_pid_path.exists)
        child_pid = int(child_pid_path.read_text().strip())

        outcome = process.stop_remote_process(host, "server", term_timeout_s=5.0)

        assert outcome == "stopped"
        assert not process.is_alive(host, "server")
        assert not (fake_remote_home / ".optimist_remote" / "run" / "server.pid").exists()

        def child_is_dead():
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                return True
            return False

        assert _wait_until(child_is_dead)

    def test_stop_on_stale_pidfile_reports_stale_and_removes_it(self, local_host):
        host, fake_remote_home = local_host
        run_dir = fake_remote_home / ".optimist_remote" / "run"
        run_dir.mkdir(parents=True)
        pid_path = run_dir / "server.pid"
        pid_path.write_text("999999999\n")  # A pid that (almost certainly) is not alive.

        outcome = process.stop_remote_process(host, "server")

        assert outcome == "stale"
        assert not pid_path.exists()

    def test_stop_on_an_empty_pidfile_reports_stale_and_removes_it(self, local_host):
        # A launch interrupted between creating the pidfile and writing the pid leaves it empty, and
        # `start_remote_process` refuses to run while any pidfile exists.
        host, fake_remote_home = local_host
        run_dir = fake_remote_home / ".optimist_remote" / "run"
        run_dir.mkdir(parents=True)
        pid_path = run_dir / "server.pid"
        pid_path.write_text("")

        outcome = process.stop_remote_process(host, "server")

        assert outcome == "stale"
        assert not pid_path.exists()
        process.start_remote_process(host, "server", command="sleep 30", workdir=str(fake_remote_home))
        process.stop_remote_process(host, "server")

    def test_stop_on_missing_pidfile_reports_missing(self, local_host):
        host, _ = local_host
        assert process.stop_remote_process(host, "server") == "missing"

    def test_stop_raises_on_non_numeric_pidfile_contents(self, local_host):
        # A corrupted pidfile must fail loudly rather than silently compose a malformed (or
        # injectable) `kill -- -<pid>` command from whatever text happens to be in the file.
        host, fake_remote_home = local_host
        run_dir = fake_remote_home / ".optimist_remote" / "run"
        run_dir.mkdir(parents=True)
        pid_path = run_dir / "server.pid"
        pid_path.write_text("not-a-pid; rm -rf /\n")

        with pytest.raises(ValueError, match="non-numeric content"):
            process.stop_remote_process(host, "server")


class TestUnreachableOrFailingHost:
    def test_is_alive_reads_a_missing_or_empty_pidfile_and_a_dead_group_as_not_alive(self, local_host):
        host, fake_remote_home = local_host
        run_dir = fake_remote_home / ".optimist_remote" / "run"
        assert not process.is_alive(host, "server")

        run_dir.mkdir(parents=True)
        pid_path = run_dir / "server.pid"
        pid_path.write_text("")
        assert not process.is_alive(host, "server")

        pid_path.write_text("999999999\n")
        assert not process.is_alive(host, "server")

    def test_an_unreachable_host_raises_instead_of_reading_as_not_alive(self, unreachable_host):
        with pytest.raises(hosts.RemoteCommandError) as error_info:
            process.is_alive(unreachable_host, "server")
        assert error_info.value.returncode == 255

    def test_stop_on_an_unreachable_host_raises_and_leaves_the_running_server_and_its_pidfile(
        self, local_host, unreachable_host
    ):
        host, fake_remote_home = local_host
        process.start_remote_process(host, "server", command="sleep 30", workdir=str(fake_remote_home))
        pid_path = fake_remote_home / ".optimist_remote" / "run" / "server.pid"
        try:
            assert _wait_until(lambda: process.is_alive(host, "server"))

            with pytest.raises(hosts.RemoteCommandError, match="rc=255"):
                process.stop_remote_process(unreachable_host, "server")

            assert pid_path.exists()
            assert process.is_alive(host, "server")
        finally:
            process.stop_remote_process(host, "server")

    def test_a_pidfile_that_cannot_be_read_is_an_error_not_a_missing_pidfile(self, local_host):
        host, fake_remote_home = local_host
        (fake_remote_home / ".optimist_remote" / "run" / "server.pid").mkdir(parents=True)

        with pytest.raises(hosts.RemoteCommandError):
            process.stop_remote_process(host, "server")
        with pytest.raises(hosts.RemoteCommandError):
            process.is_alive(host, "server")


class TestTailRemoteLog:
    def test_returns_log_contents(self, local_host):
        host, fake_remote_home = local_host
        process.start_remote_process(
            host, "server", command="echo hello-from-server; sleep 30", workdir=str(fake_remote_home)
        )
        try:
            assert _wait_until(lambda: "hello-from-server" in process.tail_remote_log(host, "server"))
        finally:
            process.stop_remote_process(host, "server")

    def test_raises_if_log_missing(self, local_host):
        host, _ = local_host
        with pytest.raises(hosts.RemoteCommandError):
            process.tail_remote_log(host, "never-started")
