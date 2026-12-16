"""One SSH port-forward tunnel process per host, carrying every forward for that host.

`ExitOnForwardFailure=yes` makes any single failed forward kill the whole tunnel process — a
deliberate fail-fast choice: a half-forwarded host is
worse than a host that visibly refuses to come up. `ServerAliveInterval`/`ServerAliveCountMax`
keep an idle tunnel from being silently dropped by a NAT/firewall.
"""

import dataclasses
import subprocess
import time
from typing import List
from typing import Optional
from typing import Sequence

from optimist_client.remote import health as _health
from optimist_client.remote import hosts as _hosts

_READY_POLL_INTERVAL_S = 0.1


@dataclasses.dataclass(frozen=True)
class TunnelForward:
    """One `-L` forward carried by an `SshTunnel`.

    Attributes:
        local_port: The port on the orchestrating machine, where `ssh` listens.
        remote_port: The port on the remote host that `ssh` connects to, through `remote_bind`.
        remote_bind: The address the *remote* side connects to (default: loopback-only on the remote host, so the
            forwarded service is not exposed beyond the tunnel).
    """

    local_port: int
    remote_port: int
    remote_bind: str = "127.0.0.1"


def _forward_argv(forward: TunnelForward) -> List[str]:
    """Returns the `["-L", spec]` ssh argv pair for one `TunnelForward`.

    The spec is `<local_port>:<remote_bind>:<remote_port>`: the local machine listens on `local_port`, forwarding to
    `remote_bind:remote_port` as resolved on the remote host.
    """
    return ["-L", "{}:{}:{}".format(forward.local_port, forward.remote_bind, forward.remote_port)]


class SshTunnel:
    """One `ssh -N` process forwarding every `TunnelForward` given for a single host."""

    def __init__(self, host: _hosts.SshHost, forwards: Sequence[TunnelForward]) -> None:
        self._host = host
        self._forwards = tuple(forwards)
        self._process: Optional[subprocess.Popen] = None

    def open(self, ready_timeout_s: float = 30.0) -> None:
        """Starts the tunnel process and blocks until every forward's local port accepts connections.

        Whatever ends the wait early, an interrupt included, closes the ssh process before the exception propagates.

        Raises:
            RuntimeError: if the ssh process exits before the forwards are ready (embeds its
                captured stderr).
            TimeoutError: if `ready_timeout_s` elapses first.
        """
        if self._process is not None:
            raise RuntimeError("SshTunnel to {} is already open".format(self._host.address))

        extra_args = [
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
        for forward in self._forwards:
            extra_args += _forward_argv(forward)
        argv = _hosts.build_ssh_argv(self._host, extra_args=extra_args)

        process = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, start_new_session=True
        )
        self._process = process
        # The process runs in its own session, so nothing else would end it when the wait is interrupted.
        try:
            self._wait_until_ready(process, ready_timeout_s)
        except BaseException:
            self.close()
            raise

    def _wait_until_ready(self, process: subprocess.Popen, ready_timeout_s: float) -> None:
        """Blocks until every forward's local port accepts connections; see `open` for what it raises."""
        pending_ports = [forward.local_port for forward in self._forwards]
        deadline = time.monotonic() + ready_timeout_s
        while True:
            returncode = process.poll()
            if returncode is not None:
                stderr = process.stderr.read() if process.stderr is not None else ""
                raise RuntimeError(
                    "ssh tunnel to {} exited (rc={}) before it was ready:\n{}".format(
                        self._host.address, returncode, stderr
                    )
                )
            still_pending = []
            for port in pending_ports:
                try:
                    _health.probe_tcp(port, timeout_s=0.5)
                except ConnectionError:
                    still_pending.append(port)
            pending_ports = still_pending
            if not pending_ports:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Timed out after {}s waiting for tunnel to {} to become ready (still pending: {})".format(
                        ready_timeout_s, self._host.address, pending_ports
                    )
                )
            time.sleep(_READY_POLL_INTERVAL_S)

    def check(self) -> None:
        """Raises if the tunnel process has exited since `open()`."""
        if self._process is None:
            raise RuntimeError("SshTunnel to {} has not been opened".format(self._host.address))
        returncode = self._process.poll()
        if returncode is not None:
            stderr = self._process.stderr.read() if self._process.stderr is not None else ""
            raise RuntimeError("ssh tunnel to {} died (rc={}):\n{}".format(self._host.address, returncode, stderr))

    def poll(self) -> Optional[int]:
        """Returns the tunnel process's exit code once it has exited, and `None` while it is running or no process
        is open."""
        return None if self._process is None else self._process.poll()

    def close(self) -> None:
        """Terminates the tunnel process, if open. Idempotent."""
        process = self._process
        self._process = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)

    def __enter__(self) -> "SshTunnel":
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
