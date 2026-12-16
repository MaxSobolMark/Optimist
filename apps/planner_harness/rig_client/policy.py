"""The policy server, and best of N on the client.

A server takes one request and answers in one of three interactive modes (`interactive_mode`):

- `generate`: N candidate chunks for the request (`candidate_actions`, [N, horizon, 20] absolute unified actions), their
  values when asked (`compute_values`) and the server has a value expert (`values`, the IQL Q of each), and a
  `session_id`; candidates are generated without their imagined futures, which cost a decode;
- `choose`: the chosen candidate of a session (`candidate_index`), which the server commits as executed (`actions`);
- `futures`: a session's imagined futures, decoded after the fact, as JPEG frames.

Best of N always runs the candidate with the highest value (the server's IQL Q), so N > 1 needs a server with a value
expert; with N = 1 the one candidate runs and no values are asked for. A server that advertises
`chooses_best_in_generate` makes that pick itself and commits it in the `generate` reply (`choose_best`), so a
request takes one round trip; with an older server the client picks and sends `choose`.

The request's frames go raw, or as H.264 clips (`request_frames`). The models trained on raw frames; conditioning them
on JPEG-encoded ones (quality 90) visibly degrades the imagined futures, while H.264 at the client's rate factor kept
them within sampling noise.

A server that stages observations (`stages_observations`) takes the request's observation ahead of time (`stage`),
so the camera frames travel while the planner side is still deciding on the prompt, and the request then carries
only the prompt (`generate_and_choose(..., staged=...)`).

Every connection carries the client's id (`Policy-Client-Id`), so a router in front of several hosts sends the
futures fetch, made on a second connection, to the host that holds the session; a router whose hosts are all busy
refuses with `websocket_client_policy.BUSY_ERROR_PREFIX` instead of queueing.

A Dream-1 bridge (metadata `policy_backend: "dream"`) speaks its own protocol instead, a baseline that reads the task
prompt alone: see `dream.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import types
import uuid

import numpy as np

from apps.planner_harness import config as _config
from optimist_client import websocket_client_policy

# The interactive protocol's keys (`optimist.policies.interactive_mot_policy`, not imported: it needs the model stack).
INTERACTIVE_MODE_KEY = "interactive_mode"
COMPUTE_VALUES_KEY = "compute_values"
CHOOSE_BEST_KEY = "choose_best"
CHOOSES_BEST_METADATA_KEY = "chooses_best_in_generate"
FRAME_ENCODING_KEY = "frame_encoding"
JPEG_FRAME_ENCODING = "jpeg"


@dataclasses.dataclass(frozen=True)
class Candidates:
    """One generated set: the candidate chunks, their values (None when not asked for), and their imagined futures as
    the server's JPEG frames, [candidate][frame], once fetched."""

    actions: np.ndarray
    values: np.ndarray | None
    session_id: str
    futures_jpeg: list[list[bytes]] | None = None


@dataclasses.dataclass(frozen=True)
class Choice:
    """A generated set and the candidate committed from it: its index, its chunk (which the robot runs), and the
    server's `policy_timing` for generating the set."""

    candidates: Candidates
    index: int
    actions: np.ndarray
    # The server's stages (`infer_ms`, `prepare_ms`, ...) and, for the generating round trip, this side's
    # (`transport_timing`): `client_encode_ms`, `round_trip_ms`, `client_unpack_ms`, `request_bytes`, and the server's
    # whole handling of the request (`server_total_ms`, from its `server_timing`) when it reports it.
    policy_timing: dict


def futures_jpeg_of(reply: dict) -> list[list[bytes]] | None:
    """A reply's futures as JPEG frames; a server that ignored the JPEG encoding and sent raw frames is refused."""
    if reply.get("futures_jpeg") is not None:
        return [list(frames) for frames in reply["futures_jpeg"]]
    if reply.get("futures") is not None:
        raise ValueError("The server sent raw futures: it does not support frame_encoding='jpeg'.")
    return None


class PolicyServer:
    """A connection to one policy server (`host:port`) under the client's id."""

    # This side's costs of the last round trip (see `Choice.policy_timing`); empty before the first, and for a server
    # in the same process. `last_stage_transport` holds the last `stage`'s, under `stage_` names.
    last_transport: Mapping[str, float] = types.MappingProxyType({})
    last_stage_transport: Mapping[str, float] = types.MappingProxyType({})

    def __init__(self, address: str, client_id: str | None = None, *, request_frames: str = "raw") -> None:
        """`request_frames` is how requests' camera frames travel (`config.Server.request_frames`)."""
        if request_frames not in _config.REQUEST_FRAMES:
            raise ValueError(f"request_frames must be one of {_config.REQUEST_FRAMES}, got {request_frames!r}.")
        self.address = address
        self.client_id = client_id or uuid.uuid4().hex
        self.request_frames = request_frames
        host, _, port = address.rpartition(":")
        h264_crf = _config.REQUEST_H264_CRF if request_frames == "h264" else None
        self._client = websocket_client_policy.WebsocketClientPolicy(host=host, port=int(port),
                                                                     client_id=self.client_id, h264_crf=h264_crf)  # fmt: skip
        self.metadata: dict = dict(self._client.get_server_metadata())

    @property
    def chooses_best(self) -> bool:
        return bool(self.metadata.get(CHOOSES_BEST_METADATA_KEY))

    @property
    def stages_observations(self) -> bool:
        return bool(self.metadata.get(websocket_client_policy.STAGES_OBSERVATIONS_METADATA_KEY))

    def stage(self, observation: dict) -> str:
        """Send a request's observation (everything but its prompt) ahead of the request; returns its id."""
        stage_id = self._client.stage(observation)
        own = self._client.last_stage_timing
        self.last_stage_transport = {"stage_encode_ms": own["encode_ms"], "stage_round_trip_ms": own["round_trip_ms"],
                                     "stage_bytes": own["request_bytes"]}  # fmt: skip
        return stage_id

    def reconnect(self) -> PolicyServer:
        """A second connection to the same server under the same id (for fetching futures alongside requests)."""
        return PolicyServer(self.address, self.client_id, request_frames=self.request_frames)

    def infer(self, request: dict) -> dict:
        reply = dict(self._client.infer(request))
        own = self._client.last_timing
        transport = {"client_encode_ms": own["encode_ms"], "round_trip_ms": own["round_trip_ms"],
                     "client_unpack_ms": own["unpack_ms"], "request_bytes": own["request_bytes"]}  # fmt: skip
        server_total = (reply.get("server_timing") or {}).get("infer_ms")
        if server_total is not None:
            transport["server_total_ms"] = float(server_total)
        self.last_transport = transport
        return reply

    def generate(self, request: dict, num_candidates: int) -> Candidates:
        """N candidates for `request`, without futures; their values only when N > 1 (best of N ranks by them).
        Nothing is committed."""
        return self._candidates_of(self._generate(request, num_candidates, choose_best=False))

    def generate_and_choose(self, request: dict, num_candidates: int, *, staged: str | None = None) -> Choice:
        """N candidates for `request` and the committed best of them (`pick_by_value`): picked by the server in the
        same round trip when it can, else here, followed by a `choose`. With `staged`, the id `stage` returned,
        `request` holds only what the staged observation lacks."""
        if staged is not None:
            request = {**request, websocket_client_policy.STAGED_OBSERVATION_KEY: staged}
        reply = self._generate(request, num_candidates, choose_best=self.chooses_best)
        candidates = self._candidates_of(reply)
        timing = {**dict(reply.get("policy_timing") or {}), **self.last_transport}
        if staged is not None:
            timing.update(self.last_stage_transport)
        if not self.chooses_best:
            index = pick_by_value(candidates)
            return Choice(candidates, index, self.choose(candidates.session_id, index), timing)
        index = int(reply["chosen_index"])
        if index != pick_by_value(candidates):
            raise RuntimeError(f"The server chose candidate {index}, not the highest-valued one ({candidates.values}).")
        return Choice(candidates, index, np.asarray(reply["actions"], dtype=np.float32), timing)

    def _generate(self, request: dict, num_candidates: int, *, choose_best: bool) -> dict:
        controls = {
            INTERACTIVE_MODE_KEY: "generate",
            "num_candidates": num_candidates,
            "decode_futures": False,
            COMPUTE_VALUES_KEY: num_candidates > 1,
            "return_observation_frames": False,
            FRAME_ENCODING_KEY: JPEG_FRAME_ENCODING,
        }
        if choose_best:
            controls[CHOOSE_BEST_KEY] = True
        return self.infer({**request, **controls})

    @staticmethod
    def _candidates_of(reply: dict) -> Candidates:
        actions = np.asarray(reply["candidate_actions"], dtype=np.float32)
        values = None if reply.get("values") is None else np.asarray(reply["values"], dtype=np.float32)
        if not np.isfinite(actions).all():
            raise RuntimeError("The server returned non-finite candidate actions.")
        if values is not None:
            if values.shape != (len(actions),):
                raise RuntimeError(
                    f"Expected one value per candidate, got {values.shape} for {len(actions)} candidates."
                )
            if not np.isfinite(values).all():
                raise RuntimeError(f"The server returned non-finite candidate values {values}.")
        return Candidates(actions, values, str(reply["session_id"]))

    def futures_jpeg(self, session_id: str) -> list[list[bytes]] | None:
        """A generated session's imagined futures, decoded now."""
        return futures_jpeg_of(self.infer({INTERACTIVE_MODE_KEY: "futures", "session_id": session_id,
                                           FRAME_ENCODING_KEY: JPEG_FRAME_ENCODING}))  # fmt: skip

    def choose(self, session_id: str, index: int) -> np.ndarray:
        reply = self.infer({INTERACTIVE_MODE_KEY: "choose", "session_id": session_id, "candidate_index": int(index)})
        return np.asarray(reply["actions"], dtype=np.float32)


def pick_by_value(candidates: Candidates) -> int:
    """The candidate with the highest value; the only one when there is one."""
    if len(candidates.actions) == 1:
        return 0
    if candidates.values is None:
        raise RuntimeError(
            f"Best of {len(candidates.actions)} picks by value, and this server returned no values: use a server with a "
            "value expert, or one candidate."
        )
    return int(np.argmax(candidates.values))
