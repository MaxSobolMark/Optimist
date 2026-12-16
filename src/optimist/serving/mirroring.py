"""Mirroring requests to the other hosts of a multi-host serving group.

Every host of a group runs the same device programs in the same order, so the leader forwards each request that runs
device programs to every follower before serving it itself, and a follower runs what it receives. A broken link is fatal
to the whole group.
"""

from collections.abc import Callable, Sequence
import dataclasses
import logging
import pickle
import selectors
import socket
import struct
import threading
import time
from typing import Literal
import uuid

from optimist.policies import interactive_mot_policy as _interactive
from optimist.serving import process_exit as _process_exit
from optimist_client import base_policy as _base_policy

_HEADER = struct.Struct("!Q")


def send_message(connection: socket.socket, payload: bytes) -> None:
    connection.sendall(_HEADER.pack(len(payload)) + payload)


def recv_message(connection: socket.socket) -> bytes:
    (length,) = _HEADER.unpack(_recv_exactly(connection, _HEADER.size))
    return _recv_exactly(connection, length)


def _recv_exactly(connection: socket.socket, num_bytes: int) -> bytes:
    chunks = []
    remaining = num_bytes
    while remaining > 0:
        chunk = connection.recv(min(remaining, 1 << 22))
        if not chunk:
            raise ConnectionError("Mirror connection closed.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def parse_address(address: str) -> tuple[str, int]:
    host, _, port = address.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"mirror_address must be host:port, got {address!r}.")
    return host, int(port)


class MirrorLeaderPolicy(_base_policy.BasePolicy):
    """Runs every request locally and each one that runs device programs, in lockstep, on every follower host too.

    A request that runs device programs (`runs_on_devices`; by default every request) is forwarded to every follower
    before the local call so all hosts issue the same device programs in the same order; "generate" requests are given
    their session id here so every host files the session under the same name. Any other request (such as an
    interactive "choose") is served by the leader alone, without waiting for a request in flight. The leader waits
    for all acknowledgments before returning a result. Failure on any host after dispatch is fatal because the
    others may have applied a state update or be waiting for it in a collective.

    A broken link to a follower is fatal to the whole group: a follower that already received a request runs
    its collectives alone and wedges, so serving on from a half-desynchronized group would hang or corrupt
    replies. The leader logs it and calls `on_fatal`, which by default exits the process non-zero (so the operator
    restarts the group); the error is re-raised only if `on_fatal` returns.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        connections: Sequence[socket.socket],
        follower_addresses: Sequence[str] | None = None,
        on_fatal: Callable[[], None] | None = None,
        *,
        runs_on_devices: Callable[[dict], bool] = lambda request: True,
        preflight: Callable[[dict], None] | None = None,
    ) -> None:
        if not connections:
            raise ValueError("A mirror leader needs at least one follower connection.")
        self._policy = policy
        self._connections = tuple(connections)
        if follower_addresses is None:
            follower_addresses = [f"follower {index}" for index in range(len(self._connections))]
        if len(follower_addresses) != len(self._connections):
            raise ValueError("Give one address per follower connection.")
        self._follower_addresses = tuple(follower_addresses)
        self._on_fatal = _process_exit.exit_without_unwinding if on_fatal is None else on_fatal
        self._runs_on_devices = runs_on_devices
        self._preflight = preflight
        self._lock = threading.Lock()

    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        if not self._runs_on_devices(obs):
            return self._policy.infer(obs)
        request = dict(obs)
        if request.get(_interactive.MODE_KEY) == _interactive.GENERATE and request.get("session_id") is None:
            request["session_id"] = uuid.uuid4().hex
        with self._lock:
            # A concurrent generation could otherwise evict a session between validation and dispatch.
            if self._preflight is not None:
                self._preflight(request)
            payload = pickle.dumps(request, protocol=pickle.HIGHEST_PROTOCOL)
            for index, connection in enumerate(self._connections):
                try:
                    send_message(connection, payload)
                except OSError:
                    logging.exception(
                        "Sending to mirror follower %s failed after reaching %d of %d followers. Restart the group.",
                        self._follower_addresses[index],
                        index,
                        len(self._connections),
                    )
                    self._on_fatal()
                    raise
            try:
                reply = self._policy.infer(request)
            except Exception:
                # A follower blocked in an unmatched collective cannot acknowledge the request.
                logging.exception("Mirror leader failed after dispatch. Restart the whole group.")
                self._on_fatal()
                raise
            try:
                self._read_acknowledgements()
            except Exception:
                logging.exception("Mirror acknowledgement failed. Restart the whole group.")
                self._on_fatal()
                raise
            return reply

    def _read_acknowledgements(self) -> None:
        """Wait for all successes or the first failure, even when another peer stalls partway through a frame."""
        with selectors.DefaultSelector() as pending:
            for connection, address in zip(self._connections, self._follower_addresses, strict=True):
                pending.register(connection, selectors.EVENT_READ, (address, bytearray()))
            while pending.get_map():
                for key, _ in pending.select():
                    address, frame = key.data
                    # Read once per readiness event. recv_message would wait for the rest of this peer's frame.
                    chunk = key.fileobj.recv(65536)
                    if not chunk:
                        raise ConnectionError(f"Mirror follower {address} disconnected before acknowledging.")
                    frame.extend(chunk)
                    if len(frame) < _HEADER.size:
                        continue
                    (length,) = _HEADER.unpack_from(frame)
                    received = len(frame) - _HEADER.size
                    if received < length:
                        continue
                    if received > length:
                        raise ValueError(f"Unexpected extra data from mirror follower {address}.")
                    acknowledgement = pickle.loads(frame[_HEADER.size :])
                    if not isinstance(acknowledgement, str) or acknowledgement != "ok":
                        raise RuntimeError(f"Mirror follower {address} failed: {acknowledgement}")
                    pending.unregister(key.fileobj)

    def reset(self) -> None:
        self._policy.reset()


def run_mirror_follower(policy: _base_policy.BasePolicy, listener: socket.socket) -> None:
    """Serve the leader's forwarded requests until it disconnects."""
    connection, peer = listener.accept()
    logging.info("Mirror follower connected to leader %s", peer)
    while True:
        try:
            request = pickle.loads(recv_message(connection))
        except ConnectionError:
            logging.info("Mirror leader disconnected; follower exiting.")
            return
        try:
            policy.infer(request)
            acknowledgement = "ok"
        except Exception as error:
            logging.exception("Mirrored request failed.")
            acknowledgement = f"{type(error).__name__}: {error}"
        send_message(connection, pickle.dumps(acknowledgement))


def connect_to_follower(address: str) -> socket.socket:
    host, port = parse_address(address)
    deadline = time.monotonic() + 300
    while True:
        try:
            return socket.create_connection((host, port))
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


@dataclasses.dataclass(frozen=True)
class MirrorPlan:
    """How this process takes part in a multi-host serving group."""

    role: Literal["leader", "follower"]
    num_processes: int
    process_id: int
    coordinator: str
    # Where a follower listens; None for the leader.
    listen_address: str | None
    # Every follower's listen address, in process-id order; empty for a follower.
    follower_addresses: tuple[str, ...]
