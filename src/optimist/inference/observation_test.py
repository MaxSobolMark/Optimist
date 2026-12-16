"""Compare LeRobot request preparation with the rig client's independent assembly, without a connection."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import history as _history
from apps.planner_harness.rig_client import robot as _robot
from apps.planner_harness.rig_client import state_bridge as _bridge
from optimist.inference.observation import ObservationHistory
from optimist.policies import yam_policy
from optimist_core import prompt_style
from optimist_core import video_observation
from optimist_core import yam_inputs


def _metadata() -> dict:
    layout = SimpleNamespace(
        row_lags=tuple(i / 10 for i in range(15, 0, -1)), row_order="oldest_first", sampler="nearest"
    )
    model = SimpleNamespace(expert_history=SimpleNamespace(action=None, state=SimpleNamespace(layout=layout)))
    return {
        "state_inputs": ["bimanual_eef"],
        "camera_crop_geometry": "tile_aspect",
        "prompt_style": dict(prompt_style.NOW_NEXT_FLORA_V2.published),
        "expert_history_contract": yam_inputs.expert_history_serving_contract(model, commanded_action_groups=()),
    }


def _tick(index: int, timestamp: float) -> tuple[dict, _robot.Observation]:
    rng = np.random.default_rng(index)
    images = {role: rng.integers(0, 256, (41, 83, 3), dtype=np.uint8) for role in _robot.CAMERA_ROLES}
    state = yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE.copy()
    state[[0, 8]] = (index / 100, -index / 100)
    current = _robot.Observation(time_s=timestamp, state=state, images_rgb=images)
    batch = {
        "timestamp": torch.tensor([timestamp], dtype=torch.float64),
        "task": ["Lift the cloth."],
        "observation.state": torch.tensor(state[None]),
    }
    for role, image in images.items():
        tensor = torch.tensor(image).permute(2, 0, 1).unsqueeze(0)
        batch[f"observation.images.{role}"] = tensor if role == "top" else tensor.float() / 255
    return batch, current


def test_request_matches_harness_on_irregular_samples_and_changed_goal():
    metadata = _metadata()
    history = ObservationHistory(metadata)
    reference = _history.History(window_s=1.5)
    for index in range(20):
        timestamp = 7 + index / 8 + (0.02 if index in (4, 7, 14) else 0)
        batch, current = _tick(index, timestamp)
        if index == 19:
            batch["task"] = ["Fold the cloth"]
            batch["next_task"] = ["Place it down."]
        history.append(batch)
        reference.push(timestamp, current.images_rgb, current.state, captured_s=timestamp)
        # Sensor drivers often refill the same frame and state buffers on the next tick.
        batch["observation.state"].zero_()
        batch["observation.images.top"].zero_()
    assert history.ready
    assert history.timestamp == current.time_s
    assert history.goal == ("Fold the cloth", "Place it down.")
    server = SimpleNamespace(
        dream=False,
        lags=_client.state_history_contract(metadata),
        crop_geometry=video_observation.camera_crop_geometry_from_server_metadata(metadata, crops_requested=True),
        bridge=_bridge.EefBridge(),
    )
    fmt = _client.RequestFormat()
    past = _client.history_inputs(reference, current.time_s, current, server, fmt)
    expected = _client.build_request(server, current, past, "Now: Fold the cloth. Next: Place it down.", fmt)
    got = history.request()
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[key], value, strict=True, err_msg=key)
        else:
            assert got[key] == value
    yam_inputs.ValidateHistoryRequest(metadata["expert_history_contract"])(got)
    got["observation/state"].fill(0)
    got[yam_policy.COMPOSITE_KEY].fill(0)
    repeated = history.request()
    np.testing.assert_array_equal(repeated["observation/state"], current.state)
    np.testing.assert_array_equal(repeated[yam_policy.COMPOSITE_KEY], expected[yam_policy.COMPOSITE_KEY])


def test_history_warms_on_measured_time_and_ties_take_the_older_sample():
    metadata = _metadata()
    metadata["expert_history_contract"]["segments"][0]["row_seconds_before_now"] = [1.5, 0.1875]
    history = ObservationHistory(metadata)
    for index in range(12):
        batch, _ = _tick(index, index / 8)
        history.append(batch)
    assert not history.ready
    with pytest.raises(ValueError, match="measured camera history"):
        history.request()
    batch, _ = _tick(12, 1.5)
    history.append(batch)
    request = history.request()
    assert request["prompt"] == "Now: Lift the cloth."
    # 1.3125 s lies exactly between 1.25 and 1.375. The 0 s sample is real, not padding.
    np.testing.assert_array_equal(request[yam_inputs.STATE_HISTORY_KEY][:, 0], np.array([0, 0.10], np.float32))
    np.testing.assert_array_equal(request[yam_inputs.STATE_HISTORY_IS_PAD_KEY], [False, False])
    np.testing.assert_array_equal(request[yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY], [1.5, 0.1875])
    history.reset()
    assert history.timestamp is None
    assert history.goal is None
    assert not history.ready
    history.append(_tick(0, 0.0)[0])
    assert not history.ready


@pytest.mark.parametrize("bad_time", [1.0, 0.5, 1.201, float("nan"), float("inf")])
def test_invalid_clock_clears_all_history(bad_time):
    history = ObservationHistory(_metadata())
    history.append(_tick(0, 1.0)[0])
    with pytest.raises(ValueError, match="timestamp"):
        history.append(_tick(1, bad_time)[0])
    assert history.timestamp is None
    assert history.goal is None
    history.append(_tick(2, 0.0)[0])
    assert history.timestamp == 0.0
    assert not history.ready


def test_direct_history_rejects_coarse_clocks_before_the_first_collapsed_frame():
    history = ObservationHistory(_metadata())
    tick, _ = _tick(0, 0.0)
    tick["timestamp"] = np.array([1.0], dtype=np.float32)
    history.append(tick)
    assert history.timestamp == 1.0
    history.reset()

    absolute = np.array([1_700_000_000 + i / 30 for i in range(2)], dtype=np.float64)
    assert absolute.astype(np.float32)[0] == absolute.astype(np.float32)[1]
    tick["timestamp"] = absolute[:1].astype(np.float32)
    with pytest.raises(ValueError, match="timestamp precision"):
        history.append(tick)
    assert history.timestamp is None
    for stamp in absolute:
        tick["timestamp"] = np.array([stamp])
        history.append(tick)
    assert history.timestamp == absolute[1]


def test_explicit_config_overrides_the_default_gap():
    class Config:
        max_gap_s = 0.1

    direct = ObservationHistory(_metadata())
    configured = ObservationHistory(_metadata(), Config())
    first, _ = _tick(0, 0.0)
    second, _ = _tick(1, 0.2)
    direct.append(first)
    configured.append(first)
    direct.append(second)
    assert direct.timestamp == 0.2
    with pytest.raises(ValueError, match="gaps at most"):
        configured.append(second)
    assert configured.timestamp is None


def test_rejects_unavailable_history_and_ambiguous_camera_geometry():
    metadata = _metadata()
    metadata["expert_history_contract"]["segments"][0]["row_seconds_before_now"] = [2.0]
    with pytest.raises(ValueError, match="exceed"):
        ObservationHistory(metadata)
    metadata = _metadata()
    del metadata["camera_crop_geometry"]
    with pytest.raises(ValueError, match="camera_crop_geometry"):
        ObservationHistory(metadata)
