"""Time a policy server with synthetic requests in the rig client's format.

Each request carries random camera frames, a fixed interior YAM pose and a Now/Next step prompt, so no robot or
recording is needed. The first call at each candidate count compiles; later ones show the steady latency.
"""

import argparse
import json
import time

import numpy as np

from apps.planner_harness import config as _harness_config
from apps.planner_harness.rig_client import client as _client
from apps.planner_harness.rig_client import policy as _rig_policy
from optimist.policies import yam_policy as _yam_policy
from optimist.policies import yam_policy_testing as _yam_policy_testing
from optimist_core import video_observation as _video_observation
from optimist_core import yam_inputs as _yam_inputs
from optimist_core import yam_kinematics as _yam_kinematics

_PROMPT = "Now: left arm: grasp shirt (shirt). Next: left arm: lift shirt (shirt)."


def _synthetic_request(metadata: dict) -> dict:
    """A request the rig client could have sent to a server with this metadata, holding the arms still."""
    state_history_lag_seconds = _client.state_history_contract(metadata)
    request_format = _client.RequestFormat()
    rng = np.random.default_rng(0)
    frames = {role: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for role in _harness_config.CAMERA_ROLES}
    poses = _yam_kinematics.joints_to_bimanual_eef(
        _yam_policy_testing.INTERIOR_JOINTS[None],
        _yam_kinematics.YamForwardKinematics(),
        _yam_policy_testing.RIG_EEF_CALIBRATION,
    )
    history_poses = history_is_pad = None
    if state_history_lag_seconds is not None:
        history_poses = np.repeat(poses, len(state_history_lag_seconds), axis=0)
        history_is_pad = np.zeros(len(state_history_lag_seconds), dtype=bool)
    request = _yam_policy.build_composited_observation(
        frames,
        poses[0],
        _PROMPT,
        composite_size=request_format.composite_size,
        source_frame_size=request_format.source_frame_size,
        tile_layout=request_format.tile_layout,
        camera_crop_scales=request_format.camera_crop_scales,
        camera_crop_geometry=_video_observation.camera_crop_geometry_from_server_metadata(
            metadata, crops_requested=True
        ),
        history_images_rgb={
            role: np.stack([frames[role]] * request_format.history_frames) for role in _harness_config.CAMERA_ROLES
        },
        state_history_poses=history_poses,
        state_history_lag_seconds=state_history_lag_seconds,
        state_history_is_pad=history_is_pad,
    )
    if metadata.get(_yam_policy.ACTION_OUTPUTS_METADATA_KEY) == _yam_policy.JOINT_ACTION_OUTPUTS:
        request[_yam_inputs.REQUEST_JOINTS_KEY] = _yam_policy_testing.INTERIOR_JOINTS.astype(np.float32)
    return request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--address", default="127.0.0.1:8000", help="HOST:PORT of the policy server or router.")
    parser.add_argument("--candidates", type=int, nargs="+", default=[1], help="Candidate counts to time (default 1).")
    parser.add_argument("--repeats", type=int, default=4, help="Requests per candidate count.")
    args = parser.parse_args()

    server = _rig_policy.PolicyServer(args.address)
    metadata = server.metadata
    print("state_inputs:", metadata.get("state_inputs"), "action_outputs:", metadata.get("action_outputs"))
    request = _synthetic_request(metadata)
    for num_candidates in args.candidates:
        for repeat in range(args.repeats):
            start = time.monotonic()
            choice = server.generate_and_choose(request, num_candidates)
            seconds = time.monotonic() - start
            actions = np.asarray(choice.actions)
            timing = {key: round(value, 3) for key, value in (choice.policy_timing or {}).items()}
            first_step = f" first step {np.round(actions[0], 3).tolist()}" if repeat == 0 else ""
            print(
                f"{num_candidates} candidates, request {repeat}: {seconds:.2f} s, actions {actions.shape}"
                f"{first_step} {json.dumps(timing)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
