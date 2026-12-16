"""One websocket address for several policy servers that each serve one client at a time.

Each client is given a backend that no other client holds, for as long as any of its connections is open, so the
backend's sessions (generate, then choose or futures) stay with the client that made them. A client's connections are
told apart from other clients' by the `CLIENT_ID_HEADER` handshake header (`WebsocketClientPolicy(client_id=...)`):
every connection carrying the same id goes to the same backend, so a second connection that fetches the futures of the
first one's sessions finds them. A connection without the header is a client of its own. When every backend is held,
the handshake is refused at once with HTTP 503 and a response body starting with
`websocket_client_policy.BUSY_ERROR_PREFIX`, so no client ever waits for another. Messages are forwarded unchanged in
both directions, starting with the backend's metadata; when the backend cannot be reached, the first message is instead
a text frame naming it. `/healthz` answers with how many backends are held.

    python -m optimist.serving.policy_router --port 8100 --backends 127.0.0.1:8001 127.0.0.1:8002
"""

import asyncio
import dataclasses
import http
import logging

import tyro
import websockets
import websockets.asyncio.client as _client
import websockets.asyncio.server as _server

from optimist_client import websocket_client_policy as _websocket_client_policy

logger = logging.getLogger(__name__)

BUSY_STATUS = http.HTTPStatus.SERVICE_UNAVAILABLE
_BACKEND_OPEN_TIMEOUT_S = 30


@dataclasses.dataclass(frozen=True)
class _Route:
    client: str
    backend: str


class PolicyRouter:
    """Gives each client one backend of `backends` for the life of its connections, or refuses it when all are held."""

    def __init__(self, backends: list[str]) -> None:
        if not backends or len(set(backends)) != len(backends):
            raise ValueError(f"The router needs distinct backends, got {backends}.")
        self._backends = backends
        # The client and backend of every connection `process_request` accepted that is still open; a backend is held
        # while any of its connections is.
        self._routes: dict[_server.ServerConnection, _Route] = {}
        self._unroute_tasks: set[asyncio.Task] = set()

    def _held_backends(self) -> dict[str, str]:
        """The client holding each held backend."""
        return {route.backend: route.client for route in self._routes.values()}

    def _backend_for(self, client: str) -> str | None:
        """The backend `client` already holds, else the first free one, else None when every backend is held."""
        held_backends = self._held_backends()
        for backend, holder in held_backends.items():
            if holder == client:
                return backend
        return next((backend for backend in self._backends if backend not in held_backends), None)

    def process_request(
        self, connection: _server.ServerConnection, request: _server.Request
    ) -> _server.Response | None:
        """Answer the health check, refuse a client when every backend is held, or route the connection."""
        if request.path == "/healthz":
            return connection.respond(
                http.HTTPStatus.OK, f"OK: {len(self._held_backends())} of {len(self._backends)} held\n"
            )
        client = request.headers.get(_websocket_client_policy.CLIENT_ID_HEADER) or (
            f"{connection.remote_address} {connection.id}"
        )
        backend = self._backend_for(client)
        if backend is None:
            logger.info("Refused %s: all %d backends are held", client, len(self._backends))
            return connection.respond(
                BUSY_STATUS,
                f"{_websocket_client_policy.BUSY_ERROR_PREFIX} all {len(self._backends)} policy hosts are in use by "
                "other clients, and this server does not queue. Try again when someone disconnects.\n",
            )
        self._routes[connection] = _Route(client, backend)
        # Dropped when the connection is lost rather than when `handle` returns: websockets calls the handler only for
        # a completed handshake, and the handshake can still fail after this (a request that is no websocket upgrade).
        unroute_task = asyncio.create_task(self._unroute_when_closed(connection))
        self._unroute_tasks.add(unroute_task)
        unroute_task.add_done_callback(self._unroute_tasks.discard)
        return None

    async def _unroute_when_closed(self, connection: _server.ServerConnection) -> None:
        await connection.wait_closed()
        route = self._routes.pop(connection)
        if route.backend not in self._held_backends():
            logger.info("%s released %s", route.client, route.backend)

    async def handle(self, connection: _server.ServerConnection) -> None:
        """Forward the connection to its backend until either side closes."""
        route = self._routes[connection]
        logger.info(
            "%s -> %s (%d of %d held)", route.client, route.backend, len(self._held_backends()), len(self._backends)
        )
        try:
            upstream = await _client.connect(
                f"ws://{route.backend}",
                compression=None,
                max_size=None,
                ping_interval=None,
                open_timeout=_BACKEND_OPEN_TIMEOUT_S,
            )
        except (OSError, websockets.InvalidHandshake) as error:
            logger.error("Backend %s unreachable: %s", route.backend, error)
            await connection.send(f"Router could not reach policy host {route.backend}: {error}")
            return
        async with upstream:
            await _pump_both_ways(connection, upstream)


async def _pump_both_ways(downstream: _server.ServerConnection, upstream: _client.ClientConnection) -> None:
    """Forward messages both ways until either side closes; errors other than a closed connection are re-raised."""

    async def pump(
        source: _server.ServerConnection | _client.ClientConnection,
        sink: _server.ServerConnection | _client.ClientConnection,
    ) -> None:
        async for message in source:
            await sink.send(message)

    tasks = [asyncio.create_task(pump(downstream, upstream)), asyncio.create_task(pump(upstream, downstream))]
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    for task in done:
        error = task.exception()
        if error is not None and not isinstance(error, websockets.ConnectionClosed):
            raise error


@dataclasses.dataclass(frozen=True)
class Args:
    # Port the router listens on.
    port: int
    # The policy servers, each "host:port".
    backends: list[str]


async def serve(args: Args) -> None:
    router = PolicyRouter(args.backends)
    async with _server.serve(
        router.handle, "0.0.0.0", args.port, compression=None, max_size=None, process_request=router.process_request
    ) as server:
        logger.info("Routing port %d to %s", args.port, args.backends)
        await server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    asyncio.run(serve(tyro.cli(Args)))
