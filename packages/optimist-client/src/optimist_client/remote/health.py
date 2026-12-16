"""Readiness probes over a forwarded local port.

Both probes talk to a plain TCP/HTTP endpoint reached through an SSH tunnel, so they need no
websocket dependency: `probe_tcp` proves the port accepts connections, `probe_healthz` proves the
server behind it answers the `WebsocketPolicyServer` `/healthz` hook
(`websocket_policy_server.py`) with 200. `wait_until_ready` retries a probe until it succeeds or a
deadline passes, then raises a `TimeoutError` chained from the last probe failure so callers see the real cause.
"""

import http.client
import socket
import time
from typing import Callable


def probe_tcp(port: int, host: str = "127.0.0.1", timeout_s: float = 5.0) -> None:
    """Raises unless a TCP connection to `host:port` succeeds."""
    try:
        connection = socket.create_connection((host, port), timeout=timeout_s)
    except OSError as error:
        raise ConnectionError("TCP probe to {}:{} failed: {}".format(host, port, error)) from error
    connection.close()


def probe_healthz(port: int, host: str = "127.0.0.1", timeout_s: float = 5.0, path: str = "/healthz") -> None:
    """Raises unless a plain HTTP GET to `path` on `host:port` returns 200."""
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise ConnectionError(
                "Health check {}:{}{} returned {} {}: {!r}".format(
                    host, port, path, response.status, response.reason, body
                )
            )
    except OSError as error:
        raise ConnectionError("Health check {}:{}{} failed: {}".format(host, port, path, error)) from error
    finally:
        connection.close()


def wait_until_ready(probe: Callable[[], None], timeout_s: float = 30.0, poll_interval_s: float = 0.5) -> None:
    """Calls `probe()` (no args, raises on failure) until it succeeds or `timeout_s` elapses.

    Raises:
        TimeoutError: on deadline, chained from the last probe failure.
    """
    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        try:
            probe()
            return
        except Exception as error:
            # A broad catch is the point here: the loop's contract is to retry any probe failure
            # until the deadline, then raise a `TimeoutError` chained from the last one (see docstring).
            last_error = error
            time.sleep(poll_interval_s)
    raise TimeoutError("Timed out after {}s waiting for readiness: {}".format(timeout_s, last_error)) from last_error
