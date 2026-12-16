"""Exercise the release probe and rig history contract without opening a connection."""

import numpy as np
import pytest

from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import fake_policy as _fake_policy
from optimist.policies import yam_policy as _yam
from optimist_core import yam_inputs
from scripts import probe_policy_server as _probe


@pytest.mark.parametrize("reads_history", [True, False])
def test_probe_builds_a_request_accepted_by_the_served_history_contract(reads_history):
    metadata = _fake_policy.metadata()
    contract = metadata["expert_history_contract"]
    if not reads_history:
        contract["segments"] = []
    metadata[_yam.ACTION_OUTPUTS_METADATA_KEY] = _yam.JOINT_ACTION_OUTPUTS

    request = _probe._synthetic_request(metadata)
    yam_inputs.ValidateHistoryRequest(contract)(request)
    assert request[yam_inputs.REQUEST_JOINTS_KEY].shape == (14,)
    if reads_history:
        np.testing.assert_array_equal(
            request[yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY], _fake_policy.STATE_HISTORY_LAGS_S
        )
        assert not request[yam_inputs.STATE_HISTORY_IS_PAD_KEY].any()
    else:
        assert yam_inputs.STATE_HISTORY_KEY not in request
        assert yam_inputs.STATE_HISTORY_LAG_SECONDS_KEY not in request
        assert yam_inputs.STATE_HISTORY_IS_PAD_KEY not in request
        assert yam_inputs.EXPERT_HISTORY_CONTRACT_VERSION_KEY not in request


def test_rig_distinguishes_a_valid_empty_history_from_missing_or_unknown_contracts():
    with pytest.raises(ValueError, match="no expert_history_contract"):
        _client.state_history_contract({})
    with pytest.raises(ValueError, match="version"):
        _client.state_history_contract({"expert_history_contract": {"version": -1, "segments": []}})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"is_pad_key": "wrong"}, "is_pad_key"),
        ({"row_seconds_before_now": [np.nan]}, "finite"),
        ({"row_seconds_before_now": [0.1, 0.1]}, "distinct"),
        ({"row_seconds_before_now": [0.1, 0.2]}, "row_order"),
        ({"row_seconds_before_now": [0.0]}, "positive"),
        ({"row_order": "most_recent_first", "row_seconds_before_now": [0.1, 0.2]}, "Unsupported"),
        ({"sampler": "legacy_linear_interpolation"}, "Unsupported"),
    ],
)
def test_rig_requires_valid_state_history_in_a_layout_it_can_build(change, message):
    metadata = _fake_policy.metadata()
    metadata["expert_history_contract"]["segments"][0].update(change)
    with pytest.raises(ValueError, match=message):
        _client.state_history_contract(metadata)


def test_rig_cannot_supply_an_action_history():
    metadata = _fake_policy.metadata()
    keys = yam_inputs.HISTORY_SEGMENT_KEYS["action"]
    metadata["expert_history_contract"]["segments"].append(
        {
            "kind": "action",
            "rows": list(keys.rows),
            "is_pad_key": keys.is_pad_key,
            "echo_key": keys.echo_key,
            "row_order": yam_inputs.ACTION_HISTORY_ROW_ORDER,
            "steps": 2,
            "step_seconds": 0.1,
        }
    )
    with pytest.raises(ValueError, match="sends states only"):
        _client.state_history_contract(metadata)
