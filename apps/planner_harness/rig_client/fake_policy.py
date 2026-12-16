"""A stand-in policy server for trying the harness with no model: it speaks the YAM servers' protocol and metadata.

    python -m apps.planner_harness.rig_client.fake_policy --port 8130

Use this server only with a simulated robot. Candidates add random position offsets to the requested poses.
Values are random so best of N has something to rank. Futures repeat the request's current composite.
It publishes the FLORA Now/Next prompt style and the state-history contract and crop geometry of
the Now/Next servers, so the client builds the same requests it would for a real server. Like them it reads 16D
gripper poses in the unified layout (`optimist_core.bimanual_arms`) and holds no calibration (`state_bridge.py`).
"""

import argparse
import io
import logging
import uuid

import numpy as np
from PIL import Image

from optimist.policies import yam_policy
from optimist.serving import websocket_policy_server
from optimist_core import image_view_config
from optimist_core import prompt_style
from optimist_core import unified_state_action_spaces as _spaces
from optimist_core import yam_inputs

ACTION_HORIZON = 90
FUTURE_FRAMES = 32  # Match the three-second LTX prediction timeline used by console playback.
# The Now/Next servers' state-history lags: 15 rows, 1.5 s to 0.1 s before now.
STATE_HISTORY_LAGS_S = tuple(round(1.5 - 0.1 * row, 1) for row in range(15))


def metadata() -> dict:
    return {
        "prompt_style": dict(prompt_style.NOW_NEXT_FLORA_V2.published),
        yam_policy.STATE_INPUTS_METADATA_KEY: list(yam_policy.MOT_REQUEST_STATE_INPUTS),
        "interactive_num_candidates": 4,
        "chooses_best_in_generate": True,
        image_view_config.CAMERA_CROP_GEOMETRY_METADATA_KEY: "tile_aspect",
        "expert_history_contract": {
            "version": yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION,
            "segments": [
                {
                    "kind": "state",
                    "row_seconds_before_now": list(STATE_HISTORY_LAGS_S),
                    "row_order": "oldest_first",
                    "sampler": "nearest",
                    "rows": [yam_inputs.STATE_HISTORY_KEY],
                    "echo_key": yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY,
                    "is_pad_key": yam_inputs.STATE_HISTORY_IS_PAD_KEY,
                }
            ],
        },
        "fake_policy": True,
    }


class FakePolicy:
    """Holds the pose; answers generate, choose and futures like an interactive YAM server."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._sessions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.requests: list[dict] = []

    def _unified_state(self, request: dict) -> np.ndarray:
        poses = np.asarray(request["observation/state"], np.float32)
        if poses.shape != (yam_inputs.BIMANUAL_EEF_POSE_DIM,):
            raise ValueError(
                f"Requests carry {yam_inputs.BIMANUAL_EEF_POSE_DIM}D gripper poses, not joints; got {poses.shape}."
            )
        return _spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(poses)

    def _hold(self, state: np.ndarray) -> np.ndarray:
        """A chunk that holds the unified 16D `state`."""
        positions = np.concatenate([state[0:3], state[3:6]])
        rotations = _spaces.quat_xyzw_to_rot6d_np(np.stack([state[6:10], state[10:14]]))
        action = np.concatenate([positions, rotations[0], rotations[1], state[14:16]]).astype(np.float32)
        return np.repeat(action[None], ACTION_HORIZON, axis=0)

    def infer(self, request: dict) -> dict:
        self.requests.append({key: value for key, value in request.items() if not isinstance(value, np.ndarray)})
        mode = request.get("interactive_mode")
        if mode == "choose":
            actions, _ = self._sessions[str(request["session_id"])]
            return {"actions": actions[int(request["candidate_index"])]}
        if mode == "futures":
            _, frames = self._sessions[str(request["session_id"])]
            return self._futures_reply(frames, request)
        hold = self._hold(self._unified_state(request))
        if mode != "generate":
            return {"actions": hold}
        count = int(request.get("num_candidates", 1))
        jitter = np.zeros((count, ACTION_HORIZON, 20), np.float32)
        jitter[..., 0:6] = self._rng.normal(0.0, 0.002, (count, 1, 6))
        candidates = hold[None] + jitter
        composite = np.asarray(request[yam_policy.COMPOSITE_KEY], np.uint8)
        futures = np.broadcast_to(composite, (count, FUTURE_FRAMES, *composite.shape))
        session = uuid.uuid4().hex
        self._sessions[session] = (candidates, futures)
        while len(self._sessions) > 8:
            self._sessions.pop(next(iter(self._sessions)))
        reply = {"candidate_actions": candidates, "session_id": session}
        if request.get("compute_values", True):
            reply["values"] = self._rng.uniform(0.2, 0.8, count).astype(np.float32)
        if request.get("choose_best"):
            if count > 1 and "values" not in reply:
                raise ValueError(f"choose_best picks the highest-valued of {count} candidates, so it needs values.")
            reply["chosen_index"] = 0 if "values" not in reply else int(np.argmax(reply["values"]))
            reply["actions"] = candidates[reply["chosen_index"]]
        if request.get("decode_futures"):
            reply.update(self._futures_reply(futures, request))
        return reply

    @staticmethod
    def _futures_reply(futures: np.ndarray, request: dict) -> dict:
        """Futures as the server sends them: JPEG frames when the request asks for that encoding, else raw."""
        if request.get("frame_encoding") != "jpeg":
            return {"futures": futures}
        encoded = []
        for frames in futures:
            candidate = []
            for frame in frames:
                buffer = io.BytesIO()
                Image.fromarray(frame).save(buffer, "JPEG", quality=85)
                candidate.append(buffer.getvalue())
            encoded.append(candidate)
        return {"futures_jpeg": encoded}

    @property
    def metadata(self) -> dict:
        return metadata()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8130)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    policy = FakePolicy()
    websocket_policy_server.WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=metadata()
    ).serve_forever()


if __name__ == "__main__":
    main()
