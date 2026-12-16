import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from optimist.policies import yam_policy_testing
from optimist.policies.yam_policy_testing import INTERIOR_JOINTS
from optimist_core import bimanual_arms
from optimist_core import serial_chain
from optimist_core import yam_kinematics

# The YAM pair of the evaluation rig, the two-arm model these tests exercise.
_YAM_PAIR = yam_kinematics.yam_pair(yam_policy_testing.RIG_EEF_CALIBRATION, yam_kinematics.YamForwardKinematics())
_CAPS = {"max_joint_step": 0.02, "max_gripper_step": 0.1}


def test_shift_along_gripper_approach_moves_each_flange_straight_ahead():
    distance = 0.03

    shifted, converged = _YAM_PAIR.shift_along_approach(INTERIOR_JOINTS, distance)

    assert converged.tolist() == [True, True]
    assert shifted.shape == (14,)
    np.testing.assert_array_equal(shifted[[6, 13]], INTERIOR_JOINTS[[6, 13]])
    for (position, quaternion), (shifted_position, shifted_quaternion) in zip(
        _flange_poses(INTERIOR_JOINTS), _flange_poses(shifted), strict=True
    ):
        approach = Rotation.from_quat(quaternion).as_matrix()[:, 2]
        delta = shifted_position - position
        assert np.linalg.norm(delta) == pytest.approx(distance, abs=1e-3)
        assert float(delta @ approach) == pytest.approx(distance, abs=1e-3)
        # Same orientation, allowing for the quaternion double cover.
        assert (
            min(np.linalg.norm(shifted_quaternion - quaternion), np.linalg.norm(shifted_quaternion + quaternion)) < 1e-2
        )


def test_shift_along_gripper_approach_backs_off_with_a_negative_distance():
    backed_off, converged = _YAM_PAIR.shift_along_approach(INTERIOR_JOINTS, -0.04)
    assert converged.all()
    restored, converged = _YAM_PAIR.shift_along_approach(backed_off, 0.04)
    assert converged.all()
    np.testing.assert_allclose(restored, INTERIOR_JOINTS, atol=2e-3)


def test_gripper_approach_sweep_plan_is_evenly_spaced_from_the_current_pose():
    plan, converged = _YAM_PAIR.approach_sweep(INTERIOR_JOINTS, 0.05, 6)

    assert plan.shape == (6, 14)
    assert converged.shape == (6, 2)
    assert converged.all()
    np.testing.assert_array_equal(plan[0], INTERIOR_JOINTS)
    start_positions = [position for position, _ in _flange_poses(plan[0])]
    for index in range(1, 6):
        for arm, (position, _) in enumerate(_flange_poses(plan[index])):
            assert np.linalg.norm(position - start_positions[arm]) == pytest.approx(0.01 * index, abs=1e-3)
    with pytest.raises(ValueError, match="at least 2 entries"):
        _YAM_PAIR.approach_sweep(INTERIOR_JOINTS, 0.05, 1)


def test_a_still_plan_is_safe():
    assert _YAM_PAIR.chunk_problem(_plan_holding_still(), _converged(), INTERIOR_JOINTS, **_CAPS) is None


def test_non_converged_solve_is_rejected():
    converged = _converged()
    converged[3, 1] = False
    reason = _YAM_PAIR.chunk_problem(_plan_holding_still(), converged, INTERIOR_JOINTS, **_CAPS)
    assert reason == f"IK found no joint solution for the right arm at 1 of {len(converged)} steps (first at step 4)"


def test_out_of_limit_target_is_rejected():
    plan = _plan_holding_still()
    # Joint 2 is bounded below by 0 in the URDF.
    plan[4, 1] = -1.0
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS)
    assert reason is not None
    assert "joint limits" in reason


def test_joint_4_target_is_accepted_down_to_i2rts_lower_limit_and_rejected_below_it():
    # The exported URDF stopped joint4 (index 3 of each arm) at -1.5708; i2rt's YAM and YAM Pro reach -1.69297.
    current_joints = INTERIOR_JOINTS.copy()
    current_joints[[3, 10]] = -1.65
    plan = np.stack([current_joints] * 8)
    assert _YAM_PAIR.chunk_problem(plan, _converged(), current_joints, **_CAPS) is None

    plan[4, [3, 10]] = -1.75
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), current_joints, **_CAPS)
    assert reason is not None
    assert "joint limits" in reason


def test_large_step_inside_the_chunk_is_rejected():
    plan = _plan_holding_still()
    plan[5:, 0] += 0.5
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS)
    assert reason is not None
    assert "rad in one step" in reason


def test_jump_from_the_current_pose_is_rejected():
    """A plan that is smooth in itself but starts far from the arm must still be refused."""
    plan = _plan_holding_still() + 0.5
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS)
    assert reason is not None
    assert "rad in one step" in reason


def test_gripper_travel_is_judged_against_its_own_cap():
    """The gripper dims carry a [0, 1] opening, so the radian cap must not be applied to them."""
    plan = _plan_holding_still()
    # Well past the 0.02 rad arm cap, but an ordinary fraction of the gripper's travel.
    plan[3:, 6] += 0.05
    assert _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS) is None


def test_wild_gripper_command_is_still_rejected():
    plan = _plan_holding_still()
    plan[3:, 13] += 0.6
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS)
    assert reason is not None
    assert "of its travel in one step" in reason


def test_seed_to_first_entry_gripper_jump_is_exempt_from_the_cap():
    """The gripper dims are absolute one-shot targets: a chunk's own first gripper command is
    routinely close to a full close/open away from the seed, and that specific step is not capped."""
    plan = _plan_holding_still()
    plan[:, 6] = 0.95  # Every entry commands the same (near-fully-open) target, seed is closed-ish.
    assert _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS) is None


def test_gripper_jump_after_the_first_entry_is_still_rejected():
    """Only the seed->first-entry gripper step is exempt; a jump later in the plan is not."""
    plan = _plan_holding_still()
    plan[0, 13] = INTERIOR_JOINTS[13]  # No jump on the exempt step...
    plan[1:, 13] = INTERIOR_JOINTS[13] + 0.6  # ...but a large one on the very next step.
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS)
    assert reason is not None
    assert "of its travel in one step" in reason


def test_single_step_plan_has_no_in_plan_gripper_check():
    """A one-entry plan is entirely the exempt seed->first-entry step, so nothing is left to cap."""
    plan = _plan_holding_still(num_steps=1)
    plan[0, 6] = INTERIOR_JOINTS[6] + 0.9
    assert _YAM_PAIR.chunk_problem(plan, _converged(num_steps=1), INTERIOR_JOINTS, **_CAPS) is None


@pytest.mark.parametrize(("invalid", "joint_index"), [(np.nan, 0), (np.inf, 6), (-np.inf, 13)])
def test_nonfinite_targets_are_rejected(invalid, joint_index):
    plan = _plan_holding_still()
    plan[0, joint_index] = invalid
    reason = _YAM_PAIR.chunk_problem(plan, _converged(), INTERIOR_JOINTS, **_CAPS)
    assert reason == "joint targets contain nonfinite values"


def test_nonfinite_measured_gripper_is_rejected():
    measured = INTERIOR_JOINTS.copy()
    measured[6] = np.nan
    assert _YAM_PAIR.chunk_problem(_plan_holding_still(), _converged(), measured, **_CAPS) == (
        "measured joints contain nonfinite values"
    )


def _flange_poses(joints: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [_YAM_PAIR.chain.fk(joints[arm_slice]) for arm_slice in (slice(0, 6), slice(7, 13))]


def _plan_holding_still(num_steps: int = 8) -> np.ndarray:
    return np.stack([INTERIOR_JOINTS] * num_steps)


def _converged(num_steps: int = 8) -> np.ndarray:
    return np.ones((num_steps, 2), dtype=bool)


def test_the_generic_chain_reproduces_the_yam_flange_poses_bit_for_bit():
    """The YAM's forward kinematics is the generic chain's: z-axis joints build the same matrices entry by entry."""
    rng = np.random.default_rng(0)
    limits = yam_kinematics.parse_joint_limits()
    joints = rng.uniform(limits[:, 0], limits[:, 1], size=(64, 6))
    chain = serial_chain.SerialChain(yam_kinematics.DEFAULT_YAM_URDF, "base_link", "link_6")
    position, quaternion = chain.fk(joints)
    yam_position, yam_quaternion = yam_kinematics.YamForwardKinematics().fk(joints)
    np.testing.assert_array_equal(position, yam_position)
    np.testing.assert_array_equal(quaternion, yam_quaternion)


def test_a_mount_turned_by_a_base_rotation_turns_the_gripper_poses_with_it():
    turn = Rotation.from_euler("z", 0.5 * np.pi).as_matrix()
    mounts = {
        side: bimanual_arms.ArmMount(
            base_position=mount.base_position,
            grasp_point_in_tip=mount.grasp_point_in_tip,
            gripper_axes_in_tip=mount.gripper_axes_in_tip,
            base_rotation=turn,
        )
        for side, mount in _YAM_PAIR.mounts.items()
    }
    turned = bimanual_arms.BimanualArms(_YAM_PAIR.chain, mounts)
    plain_poses = _YAM_PAIR.gripper_poses(INTERIOR_JOINTS.astype(np.float64))
    turned_poses = turned.gripper_poses(INTERIOR_JOINTS.astype(np.float64))
    for position, quaternion, base in (((0, 3), (3, 7), mounts["left"]), ((8, 11), (11, 15), mounts["right"])):
        plain_position = plain_poses[position[0] : position[1]] - base.base_position
        np.testing.assert_allclose(turned_poses[position[0] : position[1]] - base.base_position, turn @ plain_position,
                                   atol=1e-12)  # fmt: skip
        expected = Rotation.from_matrix(turn) * Rotation.from_quat(plain_poses[quaternion[0] : quaternion[1]])
        assert (Rotation.from_quat(turned_poses[quaternion[0] : quaternion[1]]).inv() * expected).magnitude() < 1e-9
    joints, converged = turned.joint_targets(turned_poses[None], INTERIOR_JOINTS)
    assert converged.all()
    np.testing.assert_allclose(turned.gripper_poses(joints[0]), turned_poses, atol=2e-4)


def test_a_mount_must_have_right_handed_gripper_axes():
    with pytest.raises(ValueError, match="right-handed"):
        bimanual_arms.ArmMount(base_position=np.zeros(3), grasp_point_in_tip=np.zeros(3),
                               gripper_axes_in_tip=-np.eye(3))  # fmt: skip
