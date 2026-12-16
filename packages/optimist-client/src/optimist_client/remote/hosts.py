"""SSH host addressing and single-shot remote command execution.

The stdlib-only building block the rest of `optimist_client.remote` is built on: `SshHost`
describes how to reach a remote machine, `build_ssh_argv` composes the `ssh` argv (always
`BatchMode=yes` so a missing key is an immediate error, never an interactive password prompt),
and `run_ssh` runs one remote command and raises with full argv/rc/stderr context on failure.
"""

import dataclasses
import subprocess
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple


@dataclasses.dataclass(frozen=True)
class SshHost:
    """One SSH-reachable remote host.

    Attributes:
        address: `user@host`, or an alias defined in the local SSH config.
        port: SSH port.
        identity_file: Optional private key path (`-i`).
        ssh_options: Raw `-o KEY=VALUE` strings appended after the options this module always
            sets (`BatchMode`, `ConnectTimeout`).
        ssh_executable: The `ssh` binary to invoke. Overridden by tests to point at a stub
            executable instead of a real `ssh`.
        connect_timeout_s: `-o ConnectTimeout=<n>`, in seconds.
    """

    address: str
    port: int = 22
    identity_file: Optional[str] = None
    ssh_options: Tuple[str, ...] = ()
    ssh_executable: str = "ssh"
    connect_timeout_s: float = 10.0


class RemoteCommandError(RuntimeError):
    """Raised when an `ssh` invocation exits nonzero; carries argv, return code, and stderr."""

    def __init__(self, argv: Sequence[str], returncode: int, stderr: str) -> None:
        self.argv = argv
        self.returncode = returncode
        self.stderr = stderr
        super().__init__("Remote command failed (rc={}): {}\nstderr:\n{}".format(returncode, " ".join(argv), stderr))


def build_ssh_argv(host: SshHost, extra_args: Sequence[str] = (), remote_command: Optional[str] = None) -> List[str]:
    """Composes an `ssh` argv for `host`.

    Args:
        host: The `SshHost` to connect to.
        extra_args: Extra ssh flags/args inserted before the destination (e.g. `-N`, `-L ...`).
        remote_command: If given, appended as the final argv entry, so `ssh` forwards it verbatim
            to the remote shell. Callers are responsible for quoting the fragments that compose
            it (`shlex.quote`) before assembling this string; `build_ssh_argv` does not re-quote
            it, since it must already be exactly the command line the remote shell should run.

    Returns:
        The full argv, ready for `subprocess.run`/`Popen`.
    """
    argv = [
        host.ssh_executable,
        "-p",
        str(host.port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout={}".format(int(host.connect_timeout_s)),
    ]
    if host.identity_file is not None:
        argv += ["-i", host.identity_file]
    for option in host.ssh_options:
        argv += ["-o", option]
    argv += list(extra_args)
    argv.append(host.address)
    if remote_command is not None:
        argv.append(remote_command)
    return argv


def run_ssh(
    host: SshHost, remote_command: str, timeout_s: Optional[float] = None
) -> "subprocess.CompletedProcess[str]":
    """Runs `remote_command` on `host` over a one-shot `ssh` invocation.

    Args:
        host: The `SshHost` to connect to.
        remote_command: The exact command line for the remote shell to run (already quoted by
            the caller; see `build_ssh_argv`).
        timeout_s: Optional local timeout for the `ssh` process itself.

    Returns:
        The `subprocess.CompletedProcess` on success.

    Raises:
        RemoteCommandError: if the command exits nonzero.
    """
    argv = build_ssh_argv(host, remote_command=remote_command)
    result = subprocess.run(argv, capture_output=True, universal_newlines=True, timeout=timeout_s)
    if result.returncode != 0:
        raise RemoteCommandError(argv, result.returncode, result.stderr)
    return result
