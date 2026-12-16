import numpy as np
import pytest

from apps.planner_harness import config as _config
from apps.planner_harness.rig_client import dream
from apps.planner_harness.rig_client import state_bridge as _bridge

_YAM_ARMS = _bridge.bimanual_arms(_config.RigArms.from_json({
    "name": "yam", "urdf": "third_party/i2rt_yam/yam.urdf", "base_link": "base_link", "tip_link": "link_6",
    "grasp_point_in_tip": [0, 0, 0.136], "approach_in_tip": [0, 0, 1], "jaw_in_tip": [1, 0, 0],
    "left_base": {"position": [0, 0, 0]}, "right_base": {"position": [0, -0.75, 0]},
}))  # fmt: skip


def test_dream_runs_natively_only_on_joint_robots_with_arms_the_bridge_lists():
    native = {"dream_embodiments": ["yam", "other_embodiment"]}
    assert dream.embodiment(native, "joints", "yam") == "yam"
    assert dream.embodiment(native, "bimanual_eef", "yam") == dream.OTHER_EMBODIMENT
    assert dream.embodiment(native, "joints", "franka") == dream.OTHER_EMBODIMENT
    assert dream.embodiment({}, "joints", "yam") == dream.OTHER_EMBODIMENT, "a bridge that lists none runs other arms"
    with pytest.raises(ValueError, match="none of them"):
        dream.embodiment({"dream_embodiments": ["yam"]}, "bimanual_eef", None)


def test_native_state_commanded_and_plan_keep_each_arm_and_gripper_in_place():
    joints = np.arange(14, dtype=np.float32) / 10.0
    state = dream.native_state(joints, _YAM_ARMS)
    np.testing.assert_allclose(state["state.left_arm"], joints[0:6])
    np.testing.assert_allclose(state["state.left_gripper"], joints[6:7])
    np.testing.assert_allclose(state["state.right_arm"], joints[7:13])
    np.testing.assert_allclose(state["state.right_gripper"], joints[13:14])
    commanded = dream.native_commanded(joints, _YAM_ARMS)
    np.testing.assert_allclose(commanded["q_l_chunk"], joints[0:6])
    np.testing.assert_allclose(commanded["q_r_chunk"], joints[7:13])

    reply = {"q_l_chunk": np.tile(joints[0:7], (48, 1)), "q_r_chunk": np.tile(joints[7:14], (48, 1))}
    np.testing.assert_allclose(dream.native_plan(reply, _YAM_ARMS), np.tile(joints, (48, 1)), atol=1e-6)
    with pytest.raises(ValueError, match="right chunk"):
        dream.native_plan({**reply, "q_r_chunk": np.zeros((48, 6))}, _YAM_ARMS)


def test_a_pose_plan_answering_the_poses_sent_reproduces_the_state():
    state = np.array([0.3, 0.0, 0.1, 0.3, -0.75, 0.1, 0, 0.3894, 0, 0.9211, 0, 0.3894, 0, 0.9211, 0.8, 0.4])
    state[6:10] /= np.linalg.norm(state[6:10])
    state[10:14] /= np.linalg.norm(state[10:14])
    shift_m = np.array([0.1, -0.375, 0.0])
    sent = dream.pose_state(state, shift_m)
    per_key = {}
    for side in ("left", "right"):
        for name in ("eef_xyz", "eef_rot6", "grip"):
            per_key[f"action.{side}_{name}"] = np.tile(sent[f"state.{side}_{name}"], (48, 1))
    plan = dream.pose_plan({"per_key": per_key}, shift_m)
    assert plan.shape == (48, 16)
    np.testing.assert_allclose(plan[:, :6], np.tile(state[:6], (48, 1)), atol=1e-5)
    np.testing.assert_allclose(np.abs(np.sum(plan[:, 6:10] * state[6:10], axis=1)), 1.0, atol=1e-5)
    np.testing.assert_allclose(plan[:, 14:], np.tile(state[14:], (48, 1)), atol=1e-6)


def test_a_request_sends_whole_frames_at_the_stations_size_oldest_first():
    frames = [{role: np.full((480, 640, 3), value, np.uint8) for role in dream.CAMERA_KEYS} for value in (10, 200)]
    request = dream.request(frames, [1.4, 1.6], {"state.left_arm": np.zeros(6)}, "Fold.", "episode-1", "yam",
                            {"q_l_chunk": np.zeros(6)})  # fmt: skip
    import cv2

    decoded = cv2.imdecode(np.frombuffer(request["dream_frames"]["video.overhead"][1], np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (360, 640, 3)
    assert abs(int(decoded.mean()) - 200) <= 2
    assert request["dream_embodiment"] == "yam"
    assert request["dream_commanded"]["q_l_chunk"].shape == (6,)
    assert "dream_commanded" not in dream.request(frames, [1.4, 1.6], {}, "Fold.", "episode-1", "other_embodiment")


def test_rows_past_a_joint_limit_are_held_to_it_and_the_grippers_are_untouched():
    rows = np.zeros((2, 14))
    rows[0, 1] = -0.08  # the left arm's joint2, whose lower limit is 0 (a docked YAM sits on it)
    rows[1, 8] = 9.0  # the right arm's joint2, past its upper limit
    rows[:, [6, 13]] = 1.0
    held = _YAM_ARMS.hold_to_limits(rows)
    assert held[0, 1] == 0.0
    assert held[1, 8] == _YAM_ARMS.joint_limits[1, 1]
    np.testing.assert_array_equal(held[:, [6, 13]], 1.0)
    assert _YAM_ARMS.chunk_problem(held, np.ones((2, 2), bool), held[0], max_joint_step=9.0,
                                   max_gripper_step=1.0) is None  # fmt: skip
