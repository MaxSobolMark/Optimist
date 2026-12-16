import logging
import time
from typing import Dict, Optional, Tuple

import websockets.exceptions
import websockets.sync.client
from typing_extensions import override

from optimist_client import base_policy as _base_policy
from optimist_client import image_codec as _image_codec
from optimist_client import msgpack_numpy


# The handshake header carrying the id of the client a connection belongs to. A router in front of several policy
# servers sends every connection carrying the same id to the same server, whose sessions the client's connections share.
CLIENT_ID_HEADER = "Policy-Client-Id"

# The start of the message a server or router sends instead of serving a request or connection because it is busy and
# does not queue; nothing was computed, and the same request may be sent again later.
BUSY_ERROR_PREFIX = "Server busy:"

# A server whose metadata carries this key takes a request in two messages on one connection: `stage` sends the
# observation (the bulk of the bytes, typically the camera frames) ahead of time, and a later `infer` whose request
# carries `STAGED_OBSERVATION_KEY` adds the rest (e.g. the prompt, once it is known). The server keeps a connection's
# last staged observation, under its id, until the next one replaces it.
STAGES_OBSERVATIONS_METADATA_KEY = "stages_observations"
STAGE_OBSERVATION_KEY = "__stage_observation__"
STAGED_OBSERVATION_KEY = "__staged_observation__"

# The closing handshake of a client whose request timed out may never be answered (the peer or the tunnel to it is
# gone), and the library default of 10 s would be added to the request timeout before the caller sees the error.
_CLOSE_TIMEOUT_S = 1.0


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        jpeg_quality: Optional[int] = None,
        h264_crf: Optional[int] = None,
        request_timeout_s: Optional[float] = None,
        client_id: Optional[str] = None,
    ) -> None:
        """
        Args:
            host: Server host or a full `ws://`/`wss://` URI.
            port: Server port, appended to `host` if given.
            api_key: Sent as an `Authorization: Api-Key ...` header, if given.
            jpeg_quality: If set, JPEG-encodes every `uint8` HWC 3-channel observation image and frame stack
                before sending it (see `optimist_client.image_codec`). JPEG is lossy and the
                policies this protocol serves were trained on raw frames: only enable this after
                checking action deltas on your task with it on vs. off (e.g. over a slow WAN
                tunnel, where bandwidth otherwise dominates step latency). A server that cannot decode
                JPEG frame stacks is refused at connect time.
            h264_crf: If set, H.264-encodes the same images instead, each frame stack as one clip at this constant
                rate factor (see `optimist_client.image_codec`), with the same caveat; needs PyAV, and a server whose
                metadata says it decodes H.264. Exclusive with `jpeg_quality`.
            request_timeout_s: If set, `infer()` raises `TimeoutError` when no response arrives
                within this many seconds (e.g. a dropped SSH tunnel). `None` (the default) blocks forever. The
                protocol carries no request ids, so a response that arrives after the timeout could not be told
                apart from the next request's: the client closes its connection when a request times out and
                every later `infer()` raises `RuntimeError`. Build a new client to continue.
            client_id: If set, sent as the `CLIENT_ID_HEADER` handshake header, so that a router in front of several
                servers sends this connection to the server of every other connection with the same id (a second
                connection that reads the sessions the first one made).

        Raises:
            RuntimeError: The server refused the connection (a router whose servers are all held by other clients
                gives a reason starting with `BUSY_ERROR_PREFIX`), or sent an error in place of its metadata.
        """
        if jpeg_quality is not None and h264_crf is not None:
            raise ValueError("Pick one image encoding: jpeg_quality or h264_crf.")
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._handshake_headers = {}
        if api_key:
            self._handshake_headers["Authorization"] = f"Api-Key {api_key}"
        if client_id:
            self._handshake_headers[CLIENT_ID_HEADER] = client_id
        self._jpeg_quality = jpeg_quality
        self._h264_crf = h264_crf
        self._request_timeout_s = request_timeout_s
        self._timed_out = False
        # The last `infer`'s costs on this side of the connection: milliseconds encoding its images and packing it
        # (`encode_ms`), from sending it until the reply arrived (`round_trip_ms`) and unpacking the reply
        # (`unpack_ms`), and the request's size (`request_bytes`). `last_stage_timing` holds the same for the last
        # `stage`.
        self.last_timing = {}
        self.last_stage_timing = {}
        self._stage_count = 0
        self._ws, self._server_metadata = self._wait_for_server()
        if jpeg_quality is not None and not self._server_metadata.get(_image_codec.DECODES_FRAME_STACKS_METADATA_KEY):
            self._ws.close()
            raise RuntimeError(
                f"{self._uri} predates JPEG frame-stack decoding (no "
                f"{_image_codec.DECODES_FRAME_STACKS_METADATA_KEY!r} in its metadata): connect with jpeg_quality=None."
            )
        if h264_crf is not None and not self._server_metadata.get(_image_codec.DECODES_H264_METADATA_KEY):
            self._ws.close()
            raise RuntimeError(
                f"{self._uri} cannot decode H.264 frames (no {_image_codec.DECODES_H264_METADATA_KEY!r} in its "
                "metadata): connect with h264_crf=None."
            )

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=self._handshake_headers,
                    ping_interval=None,
                    close_timeout=_CLOSE_TIMEOUT_S,
                )
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(5)
                continue
            except websockets.exceptions.InvalidStatus as error:
                response = error.response
                reason = response.body.decode(errors="replace") if response.body else ""
                raise RuntimeError(
                    f"{self._uri} refused the connection with HTTP {response.status_code}:\n{reason}"
                ) from error
            metadata = conn.recv()
            if isinstance(metadata, str):
                conn.close()
                raise RuntimeError(f"Error in inference server at {self._uri}:\n{metadata}")
            return conn, msgpack_numpy.unpackb(metadata)

    @property
    def stages_observations(self) -> bool:
        """Whether the server takes requests in two messages (`stage`, then `infer` of the rest)."""
        return bool(self._server_metadata.get(STAGES_OBSERVATIONS_METADATA_KEY))

    def stage(self, observation: dict) -> str:
        """Sends `observation` ahead of the request it belongs to, encoded as `infer` encodes requests, and returns its
        id once the server has it. The request then goes to `infer` with `STAGED_OBSERVATION_KEY` set to that id and
        only the keys `observation` lacks; the server serves the two merged.

        Raises:
            RuntimeError: The server does not stage observations (`stages_observations`), or reported an error.
        """
        if not self.stages_observations:
            raise RuntimeError(f"{self._uri} does not stage observations (no {STAGES_OBSERVATIONS_METADATA_KEY!r}).")
        self._stage_count += 1
        stage_id = str(self._stage_count)
        reply, self.last_stage_timing = self._round_trip({**observation, STAGE_OBSERVATION_KEY: stage_id})
        if reply.get("staged") != stage_id:
            raise RuntimeError(f"{self._uri} answered staging observation {stage_id} with {reply!r}.")
        return stage_id

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        """Sends `obs` to the server and returns its response.

        Raises:
            TimeoutError: No response arrived within `request_timeout_s`. The connection is closed
                and the client cannot be used again.
            RuntimeError: The server reported an error, or an earlier request timed out. A server message starting
                with `BUSY_ERROR_PREFIX` means the server computed nothing for this request because another one was
                running; the connection stays usable and the request may be sent again.
        """
        reply, self.last_timing = self._round_trip(obs)
        return reply

    def _round_trip(self, obs: dict) -> tuple:
        """`obs` sent and answered: the reply and this side's timing of it (see `last_timing`)."""
        if self._timed_out:
            raise RuntimeError(
                f"The connection to {self._uri} was closed after a request timed out (request_timeout_s="
                f"{self._request_timeout_s}), because a late response would be read as the answer to the next "
                "request. Build a new WebsocketClientPolicy to continue."
            )
        encode_start = time.monotonic()
        if self._jpeg_quality is not None:
            obs = _image_codec.encode_jpeg_images(obs, quality=self._jpeg_quality)
        elif self._h264_crf is not None:
            obs = _image_codec.encode_h264_images(obs, crf=self._h264_crf)
        data = self._packer.pack(obs)
        start_time = time.monotonic()
        self._ws.send(data)
        try:
            response = self._ws.recv(timeout=self._request_timeout_s)
        except TimeoutError as error:
            elapsed_s = time.monotonic() - start_time
            self._timed_out = True
            self._ws.close()
            raise TimeoutError(
                f"Timed out after {elapsed_s:.1f}s waiting for a response from {self._uri} "
                f"(request_timeout_s={self._request_timeout_s})"
            ) from error
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        arrived = time.monotonic()
        reply = msgpack_numpy.unpackb(response)
        timing = {
            "encode_ms": (start_time - encode_start) * 1000,
            "round_trip_ms": (arrived - start_time) * 1000,
            "unpack_ms": (time.monotonic() - arrived) * 1000,
            "request_bytes": float(len(data)),
        }
        return reply, timing

    @override
    def reset(self) -> None:
        pass
