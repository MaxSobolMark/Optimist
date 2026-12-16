"""Fixtures of the YAM serving transforms that the tests of the policies and clients around them share."""

import functools

import numpy as np

from optimist_core import unified_state_action_spaces as unified_spaces
from optimist_core import yam_inputs
from optimist_core import yam_kinematics

COMPOSITE_HEIGHT = 448
COMPOSITE_WIDTH = 544
UNIFIED_ACTION_DIM = 20
UNIFIED_STATE_DIM = 16

# A pose well inside the joint limits, per arm [joint1..joint6, gripper]. Joints 2 and 3 are
# non-negative by URDF limit, so a symmetric-looking vector is not a valid fixture here.
INTERIOR_JOINTS = np.array(
    [0.2, 1.2, 0.9, -0.4, 0.3, 0.1, 0.6, -0.2, 1.0, 1.1, -0.5, -0.3, 0.2, 0.4],
    dtype=np.float32,
)
# A YAM pair as a rig might calibrate it: the arm bases 0.75 m apart and the grippers grasping 0.136 m along the flange.
RIG_EEF_CALIBRATION = yam_kinematics.YamEefCalibration(
    right_base_position=np.array([0.0, -0.75, 0.0]),
    grasp_point_in_flange=np.array([0.0, 0.0, 0.136]),
)


def make_inputs() -> yam_inputs.YamMotInputs:
    """The YAM input transform at the composite size of the tests, mapping the state to the unified 16D layout."""
    return yam_inputs.YamMotInputs(
        composite_height=COMPOSITE_HEIGHT,
        composite_width=COMPOSITE_WIDTH,
        state_mapping=unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
    )


def action_segment(**overrides) -> dict:
    """An action segment of the expert-history contract a server publishes, with `overrides` laid over it."""
    return {
        "kind": "action",
        "steps": 46,
        "step_seconds": 1 / 30,
        "row_order": "oldest_first",
        "rows": [yam_inputs.ACTION_HISTORY_REACHED_POSES_KEY, yam_inputs.ACTION_HISTORY_COMMANDED_POSES_KEY],
        "commanded_action_groups": ["left_gripper", "right_gripper"],
        "echo_key": yam_inputs.ACTION_HISTORY_STEP_SECONDS_KEY,
        "is_pad_key": yam_inputs.ACTION_HISTORY_IS_PAD_KEY,
        **overrides,
    }


@functools.cache
def kinematics() -> tuple[yam_kinematics.YamForwardKinematics, yam_kinematics.YamInverseKinematics]:
    """One URDF parse for the whole test session; both solvers hold no state beyond their construction."""
    forward = yam_kinematics.YamForwardKinematics()
    return forward, yam_kinematics.YamInverseKinematics(forward)


def poses_of(joints: np.ndarray) -> np.ndarray:
    """The gripper poses a client sends for `joints` (any leading shape), under the evaluation rig's calibration."""
    forward, _ = kinematics()
    return yam_kinematics.joints_to_bimanual_eef(np.asarray(joints, np.float32), forward, RIG_EEF_CALIBRATION)
