"""Dream Labs' Dream-1 behind the optimist websocket protocol, the server side of the rig client's Dream backend (`dream.py`).

    PYTHONPATH=packages/optimist-client/src:. python -m apps.planner_harness.rig_client.dream_bridge \
        [--checkpoint dreamlabs/dream-1-beta] [--port 8122]

It runs in its own environment with Dream's SDK (`pip install dreamlabs`, which pins its own jax) and needs only the
optimist client from this repository; Dream's credentials are read from ~/.dreamlabs/credentials.

Each request opens or continues a Dream session in the embodiment it names (`dream_embodiment`), configured as Dream's
own station runs that robot:

- `yam`, natively on a YAM pair: the joint head on the YAM's own embodiment (`robots.adapter.YAM_EMBODIMENT`), as
  Dream's client documentation runs `dream-1-beta` on a YAM, its joint chunks run as they come, joined onto the joints
  last commanded (the request's `dream_commanded`); the state carries each arm's joints and gripper, and the client
  adds each hand's pose and grip from YAM's kinematics. (Dream's station defaults to the EEF head, its tool poses
  solved to joints by the client's IK; on our YAMs the joint head behaved clearly better.)
- `other_embodiment`, on any other arm: each hand's pose in Dream's YAM world, as the request carries it, unchecked
  against an embodiment and with no IK.

The frames of the request's window newer than the last fed go to Dream with their times, then `get_action`. A new
episode key starts a new session; one the server ended (an idle timeout) is reopened and the whole window sent again.
The reply carries every field Dream returns (`q_l_chunk`, `q_r_chunk`, `per_key`) and its timing. The metadata asks the
client for asynchronous execution (`pacing.py`) with the station's execution horizon and sync threshold.
"""

import argparse
import base64
import logging
import os
import time
import traceback
from typing import Any

import dream
from dream import pacing as dream_pacing
import numpy as np
from robots import adapter as dream_station
from websockets.sync.server import serve

from optimist_client import msgpack_numpy

logger = logging.getLogger("dream_bridge")

YAM = "yam"
OTHER_EMBODIMENT = "other_embodiment"
EMBODIMENTS = (YAM, OTHER_EMBODIMENT)
# The station's row rate and its sync threshold without System 0 (`robots.run.SYNC_ABOVE_MS`): Dream's learned motor
# tracker is not used here, the robot's own controller follows the rows.
ACTION_HZ = 20.0
SYNC_ABOVE_MS = 900.0


def session_config(embodiment: str, checkpoint: str, timeout_ms: int) -> dict:
    """`DreamClient.policy()`'s config for a session in `embodiment`."""
    config = {
        "checkpoint": checkpoint,
        "timeout_ms": timeout_ms,
        "action_hz": ACTION_HZ,
        "sync_above_ms": SYNC_ABOVE_MS,
    }
    if embodiment == YAM:
        return {**config, "embodiment": dream_station.YAM_EMBODIMENT, "ik": {"arm": "yam", "head": "joint"}}
    if embodiment == OTHER_EMBODIMENT:
        # The observation arrives in the model's own slots: no embodiment to check it against, no IK to run.
        return {**config, "strict": False, "robot": OTHER_EMBODIMENT}
    raise ValueError(f"Unknown Dream embodiment {embodiment!r}; this bridge runs {list(EMBODIMENTS)}.")


def session_observation(embodiment: str, state: dict, prompt: str) -> dict:
    """The request's state as Dream's `set_observation` takes it, with the prompt."""
    del embodiment
    observation: dict[str, Any] = {key: np.asarray(value, dtype=np.float32) for key, value in state.items()}
    observation["prompt"] = str(prompt)
    return observation


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64) if value and isinstance(value[0], (int, float, list)) else value
    return value


class Bridge:
    """One Dream client, its session in the embodiment and episode the last request named."""

    def __init__(self, checkpoint: str, timeout_ms: int) -> None:
        self.checkpoint = checkpoint
        self._timeout_ms = timeout_ms
        self._client = dream.DreamClient()
        self._embodiment: str | None = None
        self._episode: str | None = None
        self._last_frame_time = -float("inf")

    def metadata(self) -> dict:
        return {
            "policy_backend": "dream",
            "dream_embodiments": list(EMBODIMENTS),
            "async_execution": {"execution_horizon": dream_pacing.EXECUTION_HORIZON, "sync_above_ms": SYNC_ABOVE_MS},
            "checkpoint": self.checkpoint,
            "dream_client_version": dream.__version__,
            "dream_action_hz": ACTION_HZ,
        }

    def _open(self, embodiment: str) -> None:
        self._client.policy(session_config(embodiment, self.checkpoint, self._timeout_ms))
        self._embodiment = embodiment
        self._last_frame_time = -float("inf")

    def _feed(self, request: dict, observation: dict, *, all_frames: bool) -> int:
        """Hand Dream the window's frames newer than the last fed (all of them with `all_frames`), each with the
        request's state; when every one was fed before (a retry), the newest again, so the state still goes out."""
        frames, times = request["dream_frames"], [float(t) for t in request["dream_frame_times"]]
        fed = 0
        for index, frame_time in enumerate(times):
            if not all_frames and frame_time <= self._last_frame_time:
                continue
            tick = {key: base64.b64encode(bytes(stack[index])).decode() for key, stack in frames.items()}
            self._client.set_observation(tick, observation, timestamp=frame_time)
            self._last_frame_time = frame_time
            fed += 1
        if not fed:
            tick = {key: base64.b64encode(bytes(stack[-1])).decode() for key, stack in frames.items()}
            self._client.set_observation(tick, observation, timestamp=self._last_frame_time)
        return fed

    def infer(self, request: dict) -> dict:
        started = time.monotonic()
        embodiment = request["dream_embodiment"]
        reset = request["dream_episode"] != self._episode or embodiment != self._embodiment
        if embodiment != self._embodiment:
            self._open(embodiment)
        if reset:
            self._client.reset_episode()
            self._episode = request["dream_episode"]
            self._last_frame_time = -float("inf")
        observation = session_observation(embodiment, request["dream_state"], request["prompt"])
        commanded = request.get("dream_commanded")
        fed = self._feed(request, observation, all_frames=False)
        try:
            action = self._client.get_action(commanded=commanded)
        except dream.errors.DreamSessionExpired:
            logger.warning("Dream session expired; opening a new one and sending the whole window again.")
            self._open(embodiment)
            fed = self._feed(request, observation, all_frames=True)
            action = self._client.get_action(commanded=commanded)
        timing = dict(self._client.last_timing or {})
        reply = {key: _jsonable(value) for key, value in action.items()}
        reply.update({
            "dream_timing": timing,
            "dream_session_id": self._client.session_id,
            "dream_mode": self._client.mode,
            "dream_reset": reset,
            "dream_frames_fed": fed,
            "dream_bridge_s": round(time.monotonic() - started, 4),
        })  # fmt: skip
        logger.info("%s episode %s, %d frames fed%s: rtt %.0f ms, bridge %.2f s", embodiment, self._episode, fed,
                    " (new session)" if reset else "", timing.get("rtt_ms") or float("nan"),
                    reply["dream_bridge_s"])  # fmt: skip
        return reply

    def close(self) -> None:
        self._client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="dreamlabs/dream-1-beta")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8122)
    parser.add_argument("--timeout-ms", type=int, default=15000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if not os.path.exists(os.path.expanduser("~/.dreamlabs/credentials")):
        raise SystemExit("No Dream credentials at ~/.dreamlabs/credentials.")
    bridge = Bridge(args.checkpoint, args.timeout_ms)
    packer = msgpack_numpy.Packer()

    def handle(connection) -> None:
        logger.info("Client connected from %s.", connection.remote_address)
        connection.send(packer.pack(bridge.metadata()))
        while True:
            try:
                request = msgpack_numpy.unpackb(connection.recv())
                connection.send(packer.pack(bridge.infer(request)))
            except Exception as error:
                if type(error).__name__ in ("ConnectionClosed", "ConnectionClosedOK", "ConnectionClosedError"):
                    logger.info("Client disconnected.")
                    return
                logger.exception("Request failed.")
                # The optimist client raises a string reply as the server's error.
                connection.send(traceback.format_exc())

    logger.info("Dream bridge for %s on %s:%d.", args.checkpoint, args.host, args.port)
    try:
        with serve(handle, args.host, args.port, max_size=None, compression=None) as server:
            server.serve_forever()
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
