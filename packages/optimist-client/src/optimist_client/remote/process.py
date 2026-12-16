"""Remote process lifecycle (start/stop/liveness/logs) built on `hosts.run_ssh`.

Every remote process is launched under `setsid` from a non-interactive `ssh` command, so its pid
equals its own session/process-group id: `setsid <cmd> &` execs `<cmd>` in place (no double
fork), so `$!` from the launching shell is both the server's pid and its group id. That makes
`kill -- -<pid>` reach the whole group regardless of what the launch command itself spawns — the guarantee
`start_new_session=True` + `os.killpg` gives a local `Popen`, reproduced here over SSH.

Pidfile semantics are deliberately strict: `start_remote_process` raises if a pidfile already
exists, whether or not the process behind it is still alive — `stop_remote_process` (the `down`
verb's building block) is the only path that clears one, and it reports a dead-pid file as
"stale" rather than silently starting a duplicate process.
"""

import posixpath
import shlex
import time
from typing import Optional
from typing import Sequence
from typing import Tuple

from optimist_client.remote import hosts as _hosts

_DEFAULT_RUN_DIR = "~/.optimist_remote/run"
_DEFAULT_LOG_DIR = "~/.optimist_remote/logs"

# Exit codes the remote probe scripts use to report a verdict about the process, so a failure of the ssh connection
# itself (rc 255) or of any other part of a script is never mistaken for one.
_EXIT_NO_PIDFILE = 3
_EXIT_NOT_ALIVE = 4


def _quote_remote_path(path: str) -> str:
    """Shell-quotes a remote path for an `ssh` command, keeping home-relative and `$VAR` forms expandable.

    - `~` and `~/...` become `"$HOME"` (double-quoted, so it expands) followed by the shell-quoted remainder. A bare
      leading tilde before a quoted remainder would not expand: tilde expansion needs the tilde immediately followed by
      an *unquoted* `/` or the end of the word, so `~'/dir with space'` reads as a literal `~`. That is why
      `_DEFAULT_RUN_DIR` and `_DEFAULT_LOG_DIR` use `$HOME`. Adjacent quoted segments concatenate into one shell word,
      so `"$HOME"'/dir with space'` is exactly one argument. `~user/...` cannot be expanded this way (there is no local
      equivalent of another user's `$HOME`) and raises.
    - A path containing `$` elsewhere is double-quoted: variables still expand and everything else is quoted. A literal
      double quote or backtick raises. `$(...)` still runs, as the user the ssh session logs in as; the paths are the
      caller's own input, so no privilege boundary is crossed.
    - Any other path goes through `shlex.quote`, whose single quotes suppress every expansion.
    """
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"' + shlex.quote(path[1:])
    if path.startswith("~"):
        raise ValueError(
            "Remote path {!r} uses a `~user/...` form, which cannot be expanded via $HOME; "
            "use an absolute path instead.".format(path)
        )
    if "$" in path:
        if '"' in path or "`" in path:
            raise ValueError("Remote path must not contain a literal double quote or backtick: {!r}".format(path))
        return '"{}"'.format(path)
    return shlex.quote(path)


def _pid_file(name: str, pid_file: Optional[str]) -> str:
    return pid_file if pid_file is not None else "{}/{}.pid".format(_DEFAULT_RUN_DIR, name)


def _log_file(name: str, log_file: Optional[str]) -> str:
    return log_file if log_file is not None else "{}/{}.log".format(_DEFAULT_LOG_DIR, name)


def _quote_env(env: Sequence[Tuple[str, str]]) -> str:
    return " ".join("{}={}".format(key, shlex.quote(value)) for key, value in env)


def start_remote_process(
    host: _hosts.SshHost,
    name: str,
    command: str,
    workdir: str,
    env: Sequence[Tuple[str, str]] = (),
    pid_file: Optional[str] = None,
    log_file: Optional[str] = None,
    timeout_s: float = 30.0,
) -> None:
    """Starts `command` on `host` as a detached process group and records its pid.

    The remote invocation is `setsid nohup env <K=V...> bash -lc 'cd <workdir> && <command>' >
    <log_file> 2>&1 &` followed by `echo $! > <pid_file>` — two separate statements (not chained
    with `&&`) so the pidfile write captures exactly the backgrounded job's pid, not the pid of
    some larger compound command.

    Args:
        host: The `SshHost` to launch on.
        name: Logical process name; used to derive the default pidfile/log paths.
        command: The command line to run, executed via `bash -lc` on the remote host (so shell
            syntax in `command` works as expected).
        workdir: Directory to `cd` into before running `command`.
        env: `(key, value)` pairs exported into the remote command's environment.
        pid_file: Overrides the default `~/.optimist_remote/run/<name>.pid`.
        log_file: Overrides the default `~/.optimist_remote/logs/<name>.log`.
        timeout_s: Local timeout for the launching `ssh` invocation itself.

    Raises:
        RemoteCommandError: if a pidfile for `name` already exists (alive or stale), or any
            other part of the launch script fails.
    """
    pid_path = _pid_file(name, pid_file)
    log_path = _log_file(name, log_file)
    run_dir = posixpath.dirname(pid_path) or "."
    log_dir = posixpath.dirname(log_path) or "."
    quoted_pid_file = _quote_remote_path(pid_path)
    quoted_log_file = _quote_remote_path(log_path)
    inner_command = "cd {workdir} && {command}".format(workdir=_quote_remote_path(workdir), command=command)

    script_lines = [
        "set -e",
        "mkdir -p {run_dir} {log_dir}".format(run_dir=_quote_remote_path(run_dir), log_dir=_quote_remote_path(log_dir)),
        "if [ -e {pid_file} ]; then echo {message} >&2; exit 17; fi".format(
            pid_file=quoted_pid_file, message=shlex.quote("pidfile already exists: " + pid_path)
        ),
        "setsid nohup env {env} bash -lc {inner} > {log_file} 2>&1 < /dev/null &".format(
            env=_quote_env(env), inner=shlex.quote(inner_command), log_file=quoted_log_file
        ),
        "echo $! > {pid_file}".format(pid_file=quoted_pid_file),
    ]
    _hosts.run_ssh(host, "\n".join(script_lines), timeout_s=timeout_s)


def _read_pid(host: _hosts.SshHost, name: str, pid_file: Optional[str]) -> Optional[str]:
    """Returns the pid text recorded for `name` (empty for an empty pidfile), or `None` if the pidfile is absent.

    Raises:
        RemoteCommandError: if the host cannot be reached or the pidfile exists but cannot be read.
    """
    pid_path = _pid_file(name, pid_file)
    quoted_pid_file = _quote_remote_path(pid_path)
    script = "[ -e {pid_file} ] || exit {exit_code}; cat {pid_file}".format(
        pid_file=quoted_pid_file, exit_code=_EXIT_NO_PIDFILE
    )
    try:
        result = _hosts.run_ssh(host, script, timeout_s=10.0)
    except _hosts.RemoteCommandError as error:
        if error.returncode == _EXIT_NO_PIDFILE:
            return None
        raise
    return result.stdout.strip()


def is_alive(host: _hosts.SshHost, name: str, pid_file: Optional[str] = None) -> bool:
    """Returns whether the process group recorded for `name` is alive on `host`.

    A missing or empty pidfile and a recorded group that no longer exists both read as not alive.

    Raises:
        RemoteCommandError: if the host cannot be reached or the check fails for any other reason.
    """
    pid_path = _pid_file(name, pid_file)
    quoted_pid_file = _quote_remote_path(pid_path)
    script = (
        "[ -e {pid_file} ] || exit {no_pidfile}; "
        'pid=$(cat {pid_file}) || exit 1; [ -n "$pid" ] || exit {not_alive}; '
        "kill -0 -- -$pid 2>/dev/null || exit {not_alive}"
    ).format(pid_file=quoted_pid_file, no_pidfile=_EXIT_NO_PIDFILE, not_alive=_EXIT_NOT_ALIVE)
    try:
        _hosts.run_ssh(host, script, timeout_s=10.0)
    except _hosts.RemoteCommandError as error:
        if error.returncode in (_EXIT_NO_PIDFILE, _EXIT_NOT_ALIVE):
            return False
        raise
    return True


def stop_remote_process(
    host: _hosts.SshHost,
    name: str,
    pid_file: Optional[str] = None,
    term_timeout_s: float = 10.0,
    poll_interval_s: float = 0.5,
) -> str:
    """Stops the process group for `name` and removes its pidfile.

    Sends SIGTERM to the process group, polls for exit, escalates to SIGKILL after
    `term_timeout_s`, and raises if the group survives SIGKILL. A missing or already-dead
    pidfile is treated as already-stopped (and cleaned up), not an error — this is `down`'s
    explicit cleanup path, so a dead pidfile is reported as `stale` and removed.

    Returns:
        One of `"missing"` (no pidfile), `"stale"` (pidfile existed but nothing was alive, or it
        was empty because its launch was interrupted before the pid was written), or
        `"stopped"` (a live process group was terminated).

    Raises:
        RuntimeError: if the process group survives SIGKILL.
        RemoteCommandError: if the host cannot be reached or a remote command fails, so an unreachable host is
            never reported as `"missing"` or `"stale"`.
    """
    pid_path = _pid_file(name, pid_file)
    quoted_pid_file = _quote_remote_path(pid_path)
    pid_text = _read_pid(host, name, pid_file)
    if pid_text is None:
        return "missing"
    if pid_text == "":
        _hosts.run_ssh(host, "rm -f {}".format(quoted_pid_file), timeout_s=10.0)
        return "stale"
    if not pid_text.isdigit():
        # pid_text is interpolated raw into `kill -TERM/-KILL -- -{pid_text}` below; a corrupted
        # pidfile must fail loudly here rather than compose a malformed (or injectable) command.
        raise ValueError(
            "Pidfile {!r} on {} contains non-numeric content {!r}; refusing to build a kill command from it.".format(
                pid_path, host.address, pid_text
            )
        )
    if not is_alive(host, name, pid_file=pid_file):
        _hosts.run_ssh(host, "rm -f {}".format(quoted_pid_file), timeout_s=10.0)
        return "stale"

    _hosts.run_ssh(host, "kill -TERM -- -{}".format(pid_text), timeout_s=10.0)
    deadline = time.monotonic() + term_timeout_s
    while time.monotonic() < deadline:
        if not is_alive(host, name, pid_file=pid_file):
            _hosts.run_ssh(host, "rm -f {}".format(quoted_pid_file), timeout_s=10.0)
            return "stopped"
        time.sleep(poll_interval_s)

    _hosts.run_ssh(host, "kill -KILL -- -{}".format(pid_text), timeout_s=10.0)
    time.sleep(poll_interval_s)
    if is_alive(host, name, pid_file=pid_file):
        raise RuntimeError("Process group {!r} (pid {}) on {} survived SIGKILL".format(name, pid_text, host.address))
    _hosts.run_ssh(host, "rm -f {}".format(quoted_pid_file), timeout_s=10.0)
    return "stopped"


def tail_remote_log(host: _hosts.SshHost, name: str, log_file: Optional[str] = None, num_lines: int = 200) -> str:
    """Returns the last `num_lines` of the remote log for `name`.

    Raises:
        RemoteCommandError: if the log file does not exist or `tail` otherwise fails.
    """
    log_path = _log_file(name, log_file)
    script = "tail -n {num_lines} {log_file}".format(num_lines=int(num_lines), log_file=_quote_remote_path(log_path))
    result = _hosts.run_ssh(host, script, timeout_s=10.0)
    return result.stdout
