import asyncio
from collections.abc import Callable
import contextlib
import http
import logging
import time
import traceback

import websockets.asyncio.server as _server
import websockets.frames

from optimist_client import base_policy as _base_policy
from optimist_client import image_codec as _image_codec
from optimist_client import msgpack_numpy
from optimist_client import websocket_client_policy as _websocket_client_policy

logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol. See websocket_client_policy.py for a client implementation.

    Requests may carry JPEG-encoded images and frame stacks (`optimist_client.image_codec`), decoded before the policy
    sees them; the metadata sent on connect says the decoder reads stacks.

    A request may also come in two messages (`WebsocketClientPolicy.stage`): an observation marked with
    `STAGE_OBSERVATION_KEY`, decoded and kept for the connection and acknowledged at once whatever else is running,
    then the rest of the request marked with `STAGED_OBSERVATION_KEY`, served merged with it. So a client can send its
    camera frames while it is still deciding on the prompt.

    Requests never wait for one another. `runs_on_devices` tells, from an unpacked request whose JPEG images are not
    yet decoded, whether serving it runs device programs; by default every request does. Such a request is served
    when no other one is running on any connection, and is otherwise refused at once with an error string starting
    with `websocket_client_policy.BUSY_ERROR_PREFIX`; its connection stays open, so the client may send it again.
    Requests that run no device programs are served at any time. `policy.infer` runs on a worker thread, so the event
    loop keeps answering handshakes and keepalive pings during a long request.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
        runs_on_devices: Callable[[dict], bool] = lambda request: True,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = {
            **(metadata or {}),
            _image_codec.DECODES_FRAME_STACKS_METADATA_KEY: True,
            _image_codec.DECODES_H264_METADATA_KEY: True,
            _websocket_client_policy.STAGES_OBSERVATIONS_METADATA_KEY: True,
        }
        self._runs_on_devices = runs_on_devices
        self._device_request_lock = asyncio.Lock()
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection) -> None:
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        # The connection's last staged observation (decoded) and its id.
        staged: dict | None = None
        staged_id: str | None = None
        while True:
            try:
                start_time = time.monotonic()
                obs = msgpack_numpy.unpackb(await websocket.recv())
                if _websocket_client_policy.STAGE_OBSERVATION_KEY in obs:
                    staged_id = obs.pop(_websocket_client_policy.STAGE_OBSERVATION_KEY)
                    staged = await asyncio.to_thread(_image_codec.decode_images, obs)
                    decode_ms = (time.monotonic() - start_time) * 1000
                    await websocket.send(packer.pack({"staged": staged_id, "server_timing": {"decode_ms": decode_ms}}))
                    continue
                if _websocket_client_policy.STAGED_OBSERVATION_KEY in obs:
                    obs = _merge_staged(obs, staged, staged_id)
                runs_on_devices = self._runs_on_devices(obs)
                if runs_on_devices and self._device_request_lock.locked():
                    logger.info(f"Refused a request from {websocket.remote_address}: another request is running")
                    await websocket.send(
                        f"{_websocket_client_policy.BUSY_ERROR_PREFIX} another request is running on the devices, and "
                        "this server runs one at a time without queueing. Nothing was computed for this request; send "
                        "it again later."
                    )
                    continue
                async with self._device_request_lock if runs_on_devices else contextlib.nullcontext():
                    obs = await asyncio.to_thread(_image_codec.decode_images, obs)
                    infer_time = time.monotonic()
                    action = await asyncio.to_thread(self._policy.infer, obs)
                    infer_time = time.monotonic() - infer_time

                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    # We can only record the last total time since we also want to include the send time.
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _merge_staged(rest: dict, staged: dict | None, staged_id: str | None) -> dict:
    """The request `rest` completes: the staged observation it names plus its own keys, which must be new."""
    named = rest.pop(_websocket_client_policy.STAGED_OBSERVATION_KEY)
    if staged is None or named != staged_id:
        raise ValueError(f"The request names staged observation {named!r}, but the connection's is {staged_id!r}.")
    if overlap := sorted(set(rest) & set(staged)):
        raise ValueError(f"The request repeats keys of its staged observation: {overlap}.")
    return {**staged, **rest}


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
    return None
