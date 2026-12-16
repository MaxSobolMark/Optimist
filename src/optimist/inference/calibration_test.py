"""Offline profile checks against the released YAM geometry, independent of any policy weights."""

import json
from pathlib import Path

import numpy as np
import pytest

from optimist.inference.calibration import RigCalibration
from optimist.policies import yam_policy_testing as _testing
from optimist_core import unified_state_action_spaces as _spaces
from optimist_core import yam_kinematics as _yam


def _profile(path: Path, *, spacing: float = 0.75, tool: float = 0.136, left_x: float = 0.0) -> Path:
    arms = {
        "name": "yam",
        "urdf": str(_yam.DEFAULT_YAM_URDF),
        "base_link": "base_link",
        "tip_link": "link_6",
        "grasp_point_in_tip": [0, 0, tool],
        "approach_in_tip": [0, 0, 1],
        "jaw_in_tip": [1, 0, 0],
        "left_base": {"position": [left_x, 0, 0]},
        "right_base": {"position": [0, -spacing, 0]},
    }
    path.write_text(json.dumps({"name": "example", "arms": arms}))
    return path


def _calibration(path: Path) -> RigCalibration:
    return RigCalibration(path, gripper_closed=(10, 90), gripper_open=(110, 40))


def test_grasp_frames_and_driver_endpoints_round_trip(tmp_path: Path) -> None:
    rig = _calibration(_profile(tmp_path / "rig.json"))
    measured = _testing.INTERIOR_JOINTS.copy()
    measured[[6, 13]] = (10, 40)
    normalized = measured.copy()
    normalized[[6, 13]] = (0, 1)
    poses = rig.request_state(measured)
    np.testing.assert_allclose(poses, _testing.poses_of(normalized), atol=1e-6)
    np.testing.assert_array_equal(measured[[6, 13]], [10, 40])

    actions = _spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(np.stack([poses, poses]))
    actions[1, 18:] = (0.25, 0.75)
    targets = rig.joint_targets(actions, measured)
    np.testing.assert_allclose(targets[0], measured, atol=1e-3)
    np.testing.assert_allclose(targets[1, [6, 13]], [35, 52.5], atol=1e-5)
    actions[1, 0] = 10
    with pytest.raises(ValueError, match="IK"):
        rig.joint_targets(actions, measured)


def test_calibration_changes_pose_and_identity(tmp_path: Path) -> None:
    path = tmp_path / "rig.json"
    rig = _calibration(_profile(path))
    wider = _calibration(_profile(path, spacing=0.85))
    longer = _calibration(_profile(path, tool=0.236))
    other_ranges = RigCalibration(path, gripper_closed=(10, 90), gripper_open=(100, 40))
    assert len({r.calibration_sha256 for r in (rig, wider, longer, other_ranges)}) == 4
    measured = _testing.INTERIOR_JOINTS.copy()
    measured[[6, 13]] = (60, 65)
    poses = rig.request_state(measured)
    delta = wider.request_state(measured) - poses
    expected = np.zeros(16)
    expected[9] = -0.1
    np.testing.assert_allclose(delta, expected, atol=1e-6)
    tool_shift = longer.request_state(measured)[:3] - poses[:3]
    np.testing.assert_allclose(np.linalg.norm(tool_shift), 0.1, atol=1e-6)
    assert np.linalg.norm(tool_shift[:2]) > 0.01


def test_invalid_profile_and_invalid_readings_fail(tmp_path: Path) -> None:
    path = tmp_path / "rig.json"
    with pytest.raises(ValueError, match="left base"):
        _calibration(_profile(path, left_x=1.0))
    with pytest.raises(ValueError, match="distinct"):
        RigCalibration(_profile(path), gripper_closed=(1, 0), gripper_open=(1, 1))
    rig = _calibration(path)
    measured = _testing.INTERIOR_JOINTS.copy()
    with pytest.raises(ValueError, match="range"):
        rig.request_state(measured)
    measured[0] = 100
    with pytest.raises(ValueError, match="URDF limits"):
        rig.request_state(measured)
