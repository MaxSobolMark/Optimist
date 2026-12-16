import asyncio
import socket

import pytest
import websockets
import websockets.asyncio.client as _client
import websockets.asyncio.server as _server

from optimist.serving import policy_router as _router
from optimist_client import websocket_client_policy as _websocket_client_policy


async def _port_echoing_backend(connection):
    """A stand-in policy server: its metadata and every reply name its port, so a test sees which backend answered."""
    port = connection.local_address[1]
    await connection.send(f"metadata {port}")
    async for message in connection:
        await connection.send(f"{port}:{message}")


async def _run_with_router(num_backends: int, test):
    """Runs `test(connect, router_port)` against a router in front of `num_backends` port-echoing backends."""
    backends = [await _server.serve(_port_echoing_backend, "127.0.0.1", 0) for _ in range(num_backends)]
    router = _router.PolicyRouter([f"127.0.0.1:{backend.sockets[0].getsockname()[1]}" for backend in backends])
    front = await _server.serve(router.handle, "127.0.0.1", 0, process_request=router.process_request)
    router_port = front.sockets[0].getsockname()[1]

    async def connect(client_id: str | None = None):
        headers = None if client_id is None else {_websocket_client_policy.CLIENT_ID_HEADER: client_id}
        connection = await _client.connect(f"ws://127.0.0.1:{router_port}", additional_headers=headers)
        metadata = await connection.recv()
        return connection, metadata.split()[-1]

    try:
        await test(connect, router_port)
    finally:
        front.close()
        for backend in backends:
            backend.close()


async def _plain_http_get(port: int, headers: str = "") -> bytes:
    """Sends a GET of `/` that is no websocket upgrade and returns the whole response."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}\r\n".encode())
    await writer.drain()
    response = await reader.read()
    writer.close()
    return response


def test_connections_with_one_client_id_share_a_backend_and_other_clients_get_their_own():
    async def test(connect, _router_port):
        _main, main_backend = await connect("a")
        futures, futures_backend = await connect("a")
        assert futures_backend == main_backend
        await futures.send("futures")
        assert await futures.recv() == f"{main_backend}:futures"
        _, other_backend = await connect("b")
        _, anonymous_backend = await connect()
        assert len({main_backend, other_backend, anonymous_backend}) == 3

    asyncio.run(_run_with_router(3, test))


def test_a_client_is_refused_at_once_while_every_backend_is_held():
    async def test(connect, _router_port):
        await connect("a")
        with pytest.raises(websockets.InvalidStatus) as refusal:
            await asyncio.wait_for(connect("b"), timeout=5)
        assert refusal.value.response.status_code == _router.BUSY_STATUS
        assert refusal.value.response.body.startswith(_websocket_client_policy.BUSY_ERROR_PREFIX.encode())

    asyncio.run(_run_with_router(1, test))


def test_a_refused_websocket_client_policy_raises_the_busy_reason():
    async def test(connect, router_port):
        await connect("a")
        with pytest.raises(RuntimeError, match=_websocket_client_policy.BUSY_ERROR_PREFIX):
            await asyncio.to_thread(_websocket_client_policy.WebsocketClientPolicy, "127.0.0.1", router_port)

    asyncio.run(_run_with_router(1, test))


def test_a_backend_is_freed_only_when_the_last_connection_of_its_client_closes():
    async def test(connect, _router_port):
        main, main_backend = await connect("a")
        futures, _ = await connect("a")
        await futures.close()
        await asyncio.sleep(0.2)
        with pytest.raises(websockets.InvalidStatus):
            await connect("b")
        await main.close()
        await asyncio.sleep(0.2)
        _, backend = await connect("b")
        assert backend == main_backend

    asyncio.run(_run_with_router(1, test))


def test_a_request_that_is_no_websocket_upgrade_holds_no_backend():
    async def test(connect, router_port):
        assert b" 426 " in (await _plain_http_get(router_port)).split(b"\r\n")[0]
        await _plain_http_get(router_port, f"{_websocket_client_policy.CLIENT_ID_HEADER}: a\r\n")
        await asyncio.sleep(0.2)
        await connect("b")

    asyncio.run(_run_with_router(1, test))


def test_a_websocket_client_policy_whose_backend_is_unreachable_raises_the_routers_reason():
    with socket.socket() as unused_socket:
        unused_socket.bind(("127.0.0.1", 0))
        unreachable_backend = f"127.0.0.1:{unused_socket.getsockname()[1]}"

    async def test():
        router = _router.PolicyRouter([unreachable_backend])
        async with _server.serve(router.handle, "127.0.0.1", 0, process_request=router.process_request) as front:
            router_port = front.sockets[0].getsockname()[1]
            with pytest.raises(RuntimeError, match=f"could not reach policy host {unreachable_backend}"):
                await asyncio.to_thread(_websocket_client_policy.WebsocketClientPolicy, "127.0.0.1", router_port)

    asyncio.run(test())


def test_the_router_refuses_repeated_backends():
    with pytest.raises(ValueError, match="distinct"):
        _router.PolicyRouter(["host:1", "host:1"])
