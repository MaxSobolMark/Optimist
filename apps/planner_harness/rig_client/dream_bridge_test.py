"""The Dream bridge against a stand-in for Dream's SDK (the real one lives in the bridge's own environment)."""

import importlib
import sys
import types

import numpy as np
import pytest

from apps.planner_harness.rig_client import dream
from apps.planner_harness.rig_client import pacing

_YAM_EMBODIMENT = {"state": {"right_arm": [0, 6]}, "action": {"right_arm": [0, 6]}, "video": {}}


class _SessionExpiredError(Exception):
    pass


class _FakeDreamClient:
    """Records every call; `expire_next` makes the next get_action fail as an ended session does."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.expire_next = False
        self.last_timing, self.session_id, self.mode = {"rtt_ms": 300.0}, "session", "async"

    def policy(self, config: dict) -> None:
        self.calls.append(("policy", config))

    def reset_episode(self) -> None:
        self.calls.append(("reset",))

    def set_observation(self, frames: dict, observation: dict, *, timestamp: float) -> None:
        self.calls.append(("observe", timestamp, observation))

    def get_action(self, *, commanded=None) -> dict:
        self.calls.append(("act", commanded))
        if self.expire_next:
            self.expire_next = False
            raise _SessionExpiredError()
        return {"q_l_chunk": np.zeros((48, 7)), "q_r_chunk": np.zeros((48, 7))}

    def close(self) -> None: ...


@pytest.fixture
def bridge_module(monkeypatch):
    sdk = types.SimpleNamespace(__version__="test", DreamClient=_FakeDreamClient,
                                errors=types.SimpleNamespace(DreamSessionExpired=_SessionExpiredError),
                                pacing=types.SimpleNamespace(EXECUTION_HORIZON=30))  # fmt: skip
    station = types.SimpleNamespace(adapter=types.SimpleNamespace(YAM_EMBODIMENT=_YAM_EMBODIMENT))
    monkeypatch.setitem(sys.modules, "dream", sdk)
    monkeypatch.setitem(sys.modules, "dream.pacing", sdk.pacing)
    monkeypatch.setitem(sys.modules, "robots", station)
    monkeypatch.setitem(sys.modules, "robots.adapter", station.adapter)
    monkeypatch.delitem(sys.modules, "apps.planner_harness.rig_client.dream_bridge", raising=False)
    return importlib.import_module("apps.planner_harness.rig_client.dream_bridge")


def _request(episode: str, embodiment: str, times=(1.4, 1.6)) -> dict:
    frames = {key: [b"jpeg"] * len(times) for key in dream.CAMERA_KEYS.values()}
    state = {f"state.{side}_{part}": np.zeros(width) for side in ("left", "right")
             for part, width in (("arm", 6), ("gripper", 1))}  # fmt: skip
    request = {"dream_frames": frames, "dream_frame_times": list(times), "dream_state": state, "prompt": "Fold.",
               "dream_episode": episode, "dream_embodiment": embodiment}  # fmt: skip
    if embodiment == "yam":
        request["dream_commanded"] = {"q_l_chunk": np.zeros(6), "q_r_chunk": np.ones(6)}
    return request


def test_its_metadata_is_what_the_client_reads(bridge_module):
    metadata = bridge_module.Bridge("dreamlabs/dream-1-beta", 15000).metadata()
    assert dream.is_dream(metadata)
    assert metadata[dream.EMBODIMENTS_METADATA_KEY] == ["yam", dream.OTHER_EMBODIMENT]
    assert pacing.AsyncExecution.from_metadata(metadata) == pacing.AsyncExecution(30, 900.0)


def test_a_yam_session_runs_the_joint_head_with_its_commanded_joints(bridge_module):
    bridge = bridge_module.Bridge("dreamlabs/dream-1-beta", 15000)
    client = bridge._client
    reply = bridge.infer(_request("episode-1", "yam"))

    kind, config = client.calls[0]
    assert kind == "policy"
    assert config["embodiment"] is _YAM_EMBODIMENT
    assert config["ik"] == {"arm": "yam", "head": "joint"}
    assert (config["action_hz"], config["sync_above_ms"]) == (20.0, 900.0)
    assert client.calls[1] == ("reset",)
    observed = [call for call in client.calls if call[0] == "observe"]
    assert [call[1] for call in observed] == [1.4, 1.6]
    observation = observed[-1][2]
    assert "state.left_grip" not in observation, "the client adds the grips from the grippers"
    assert observation["prompt"] == "Fold."
    assert client.calls[-1][0] == "act"
    assert sorted(client.calls[-1][1]) == ["q_l_chunk", "q_r_chunk"]
    assert reply["q_l_chunk"].shape == (48, 7)
    assert reply["dream_reset"]


def test_a_session_continues_feeding_only_newer_frames_and_resets_on_a_new_episode(bridge_module):
    bridge = bridge_module.Bridge("dreamlabs/dream-1-beta", 15000)
    client = bridge._client
    bridge.infer(_request("episode-1", "other_embodiment"))
    client.calls.clear()
    reply = bridge.infer(_request("episode-1", "other_embodiment", times=(1.6, 1.8)))
    assert not reply["dream_reset"]
    assert reply["dream_frames_fed"] == 1
    assert [call[0] for call in client.calls] == ["observe", "act"]
    assert client.calls[-1] == ("act", None)

    client.calls.clear()
    bridge.infer(_request("episode-2", "other_embodiment", times=(0.2, 0.4)))
    assert [call[0] for call in client.calls] == ["reset", "observe", "observe", "act"], "same embodiment: no policy"


def test_an_ended_session_is_reopened_and_sent_the_whole_window(bridge_module):
    bridge = bridge_module.Bridge("dreamlabs/dream-1-beta", 15000)
    client = bridge._client
    bridge.infer(_request("episode-1", "yam"))
    client.calls.clear()
    client.expire_next = True
    reply = bridge.infer(_request("episode-1", "yam", times=(1.6, 1.8)))
    assert [call[0] for call in client.calls] == ["observe", "act", "policy", "observe", "observe", "act"]
    assert reply["dream_frames_fed"] == 2
