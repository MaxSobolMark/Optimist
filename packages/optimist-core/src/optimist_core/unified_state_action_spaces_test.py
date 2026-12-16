"""Tests for FPS-aware interpolation functions."""

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agibot_g2_kinematics as agibot_g2_kinematics
import optimist_core.array_typing as at
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces


class TestDimensionSpec:
    """Tests for DimensionSpec validation."""

    def test_invalid_start_idx(self):
        with pytest.raises(ValueError, match="start_idx must be >= 0"):
            state_action_spaces.DimensionSpec("position", -1, 3, "linear", chunk_delta=True)

    def test_invalid_end_idx(self):
        with pytest.raises(ValueError, match=r"end_idx .* must be > start_idx"):
            state_action_spaces.DimensionSpec("position", 3, 3, "linear", chunk_delta=True)

    def test_slerp_requires_4_dimensions(self):
        with pytest.raises(ValueError, match="SLERP interpolation requires exactly 4 dimensions"):
            state_action_spaces.DimensionSpec("rotation", 0, 3, "slerp", chunk_delta=True)


class TestStateActionSpaceSpec:
    """Tests for StateActionSpaceSpec validation."""

    def test_dimension_exceeds_total_dim(self):
        with pytest.raises(ValueError, match="exceeds total_dim"):
            state_action_spaces.StateActionSpaceSpec(
                total_dim=5,
                dimensions=(state_action_spaces.DimensionSpec("position", 0, 6, "linear", chunk_delta=True),),
            )

    def test_duplicate_dimension_coverage(self):
        with pytest.raises(ValueError, match="covered by multiple DimensionSpecs"):
            state_action_spaces.StateActionSpaceSpec(
                total_dim=5,
                dimensions=(
                    state_action_spaces.DimensionSpec("position", 0, 3, "linear", chunk_delta=True),
                    state_action_spaces.DimensionSpec("overlap", 2, 5, "linear", chunk_delta=True),
                ),
            )

    def test_uncovered_dimensions(self):
        with pytest.raises(ValueError, match=r"Dimensions .* are not covered"):
            state_action_spaces.StateActionSpaceSpec(
                total_dim=5,
                dimensions=(state_action_spaces.DimensionSpec("position", 0, 3, "linear", chunk_delta=True),),
            )


class TestActionSpaceMapping:
    """Tests for ActionSpaceMapping."""

    def test_get_action_mask(self):
        source_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=3,
            dimensions=(state_action_spaces.DimensionSpec("position", 0, 3, "linear", chunk_delta=True),),
        )
        target_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=6,
            dimensions=(
                state_action_spaces.DimensionSpec("position_a", 0, 3, "linear", chunk_delta=True),
                state_action_spaces.DimensionSpec("position_b", 3, 6, "linear", chunk_delta=True),
            ),
        )
        mapping = state_action_spaces.ActionSpaceMapping(
            source_spec=source_spec,
            target_spec=target_spec,
            dimension_mapping={"position": (3, 6)},  # Map to position_b
        )
        mask = mapping.get_action_mask()
        np.testing.assert_array_equal(mask, [False, False, False, True, True, True])

    def test_apply_mapping_basic(self):
        """Test basic mapping from source to target space with zero-padding."""
        source_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=3,
            dimensions=(state_action_spaces.DimensionSpec("position", 0, 3, "linear", chunk_delta=True),),
        )
        target_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=6,
            dimensions=(
                state_action_spaces.DimensionSpec("position_a", 0, 3, "linear", chunk_delta=True),
                state_action_spaces.DimensionSpec("position_b", 3, 6, "linear", chunk_delta=True),
            ),
        )
        mapping = state_action_spaces.ActionSpaceMapping(
            source_spec=source_spec,
            target_spec=target_spec,
            dimension_mapping={"position": (3, 6)},  # Map to position_b
        )
        # Input: 3D position
        actions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        result = mapping.apply_mapping_np(actions)
        # Expected: zeros in first 3 dims, mapped values in last 3
        expected = [[0.0, 0.0, 0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 4.0, 5.0, 6.0]]
        np.testing.assert_allclose(result, expected)

    def test_apply_mapping_multiple_dimensions(self):
        """Test mapping multiple dimension groups to different target regions."""
        source_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=4,
            dimensions=(
                state_action_spaces.DimensionSpec("position", 0, 3, "linear", chunk_delta=True),
                state_action_spaces.DimensionSpec("gripper", 3, 4, "step", chunk_delta=True),
            ),
        )
        target_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=7,
            dimensions=(
                state_action_spaces.DimensionSpec("left_gripper", 0, 1, "step", chunk_delta=True),
                state_action_spaces.DimensionSpec("right_position", 1, 4, "linear", chunk_delta=True),
                state_action_spaces.DimensionSpec("right_gripper", 4, 5, "step", chunk_delta=True),
                state_action_spaces.DimensionSpec("base", 5, 7, "linear", chunk_delta=False),
            ),
        )
        mapping = state_action_spaces.ActionSpaceMapping(
            source_spec=source_spec,
            target_spec=target_spec,
            dimension_mapping={
                "position": (1, 4),  # Map to right_position
                "gripper": (4, 5),  # Map to right_gripper
            },
        )
        actions = np.array([[1.0, 2.0, 3.0, 0.5]], dtype=np.float32)
        result = mapping.apply_mapping_np(actions)
        # Expected: [0 (left_gripper), 1, 2, 3 (position), 0.5 (gripper), 0, 0 (base)]
        expected = [[0.0, 1.0, 2.0, 3.0, 0.5, 0.0, 0.0]]
        np.testing.assert_allclose(result, expected)


class TestGroupCorrection:
    """Tests for GroupCorrection and its integration into ActionSpaceMapping."""

    def test_vector3_axis_swap_sign_scale(self):
        correction = state_action_spaces.GroupCorrection(
            kind="vector3", axis_perm=(1, 0, 2), axis_sign=(1.0, 1.0, -1.0), scale=0.001
        )
        out = correction.apply_np(np.array([[1000.0, 2000.0, 3000.0]], dtype=np.float32))
        np.testing.assert_allclose(out, [[2.0, 1.0, -3.0]], atol=1e-6)

    def test_vector3_is_block_wise_for_6d_velocity(self):
        correction = state_action_spaces.GroupCorrection(
            kind="vector3", axis_perm=(1, 0, 2), axis_sign=(1.0, -1.0, 1.0), scale=1.0
        )
        assert correction.matches_source_width(6)
        assert not correction.matches_source_width(4)
        out = correction.apply_np(np.array([[10.0, 20.0, 30.0, 1.0, 2.0, 3.0]], dtype=np.float32))
        np.testing.assert_allclose(out, [[20.0, -10.0, 30.0, 2.0, -1.0, 3.0]], atol=1e-6)

    def test_scalar_affine_polarity_and_range(self):
        correction = state_action_spaces.GroupCorrection(kind="scalar_affine", in_min=-1.0, in_max=1.0, flip=True)
        # [-1, 1] with flip -> -1 (min) maps to open (1), +1 (max) maps to closed (0).
        np.testing.assert_allclose(correction.apply_np(np.array([-1.0, 0.0, 1.0], dtype=np.float32)), [1.0, 0.5, 0.0])

    def test_quaternion_identity_is_noop(self):
        correction = state_action_spaces.GroupCorrection(
            kind="quaternion", frame_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        quats = Rotation.from_euler("xyz", [[0.3, -0.2, 0.5]]).as_quat().astype(np.float32)
        np.testing.assert_allclose(correction.apply_np(quats), quats, atol=1e-6)

    def test_quaternion_frame_change_maps_spin_axis(self):
        # S = Rz(90deg): a pure spin about dataset-x must become a spin about canonical-y.
        frame = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        correction = state_action_spaces.GroupCorrection(kind="quaternion", frame_matrix=tuple(map(tuple, frame)))
        spin_x = Rotation.from_euler("x", 40, degrees=True).as_quat()[None].astype(np.float32)
        corrected_axis = Rotation.from_quat(correction.apply_np(spin_x)[0]).as_rotvec()
        np.testing.assert_allclose(np.abs(corrected_axis / np.linalg.norm(corrected_axis)), [0, 1, 0], atol=1e-5)

    def test_quaternion_zero_padding_stays_zero(self):
        correction = state_action_spaces.GroupCorrection(
            kind="quaternion", frame_matrix=((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        )
        padded = np.zeros((2, 4), dtype=np.float32)
        np.testing.assert_allclose(correction.apply_np(padded), padded)

    def test_quaternion_body_matrix_post_multiplies(self):
        # body_matrix B is a body-frame post-multiply: R_canon = S · R · Sᵀ · B. With S = identity,
        # the result must equal R · B (a body-frame change a world-frame similarity cannot express).
        body = Rotation.from_euler("x", 180, degrees=True).as_matrix()
        correction = state_action_spaces.GroupCorrection(
            kind="quaternion",
            frame_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            body_matrix=tuple(map(tuple, body)),
        )
        raw = Rotation.from_euler("xyz", [[0.3, -0.2, 0.5]]).as_matrix()[0]
        corrected_quat = correction.apply_np(Rotation.from_matrix(raw).as_quat()[None].astype(np.float32))
        corrected = Rotation.from_quat(corrected_quat[0]).as_matrix()
        np.testing.assert_allclose(corrected, raw @ body, atol=1e-5)

    def test_body_matrix_only_valid_for_quaternion(self):
        with pytest.raises(ValueError, match="body_matrix is only valid"):
            state_action_spaces.GroupCorrection(
                kind="vector3",
                axis_perm=(0, 1, 2),
                axis_sign=(1.0, 1.0, 1.0),
                body_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            )

    def test_empty_corrections_is_backward_compatible(self):
        # With no corrections, apply_mapping_np is a pure gather: source values pass through
        # untransformed into their remapped slots (the behavior before GroupCorrection existed).
        mapping = dataclasses.replace(state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D, corrections={})
        x = np.arange(16, dtype=np.float32)[None]
        y = mapping.apply_mapping_np(x)
        np.testing.assert_array_equal(y[:, 0:3], x[:, 0:3])  # left_pos passes through
        np.testing.assert_array_equal(y[:, 6:10], x[:, 3:7])  # left_quat source [3:7] -> target [6:10], untransformed
        np.testing.assert_array_equal(y[:, 14:15], x[:, 7:8])  # left_gripper source [7] -> target [14]

    def test_mapping_applies_correction_to_named_group(self):
        mapping = dataclasses.replace(
            state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
            corrections={
                "left_gripper": state_action_spaces.GroupCorrection(
                    kind="scalar_affine", in_min=-1.0, in_max=1.0, flip=True
                )
            },
        )
        x = np.random.RandomState(0).randn(4, 16).astype(np.float32)
        out = mapping.apply_mapping_np(x)
        expected = 1.0 - np.clip((x[:, 7:8] + 1.0) / 2.0, 0.0, 1.0)  # RoboCOIN left_gripper source idx 7
        np.testing.assert_allclose(out[:, 14:15], expected, atol=1e-6)

    def test_robocoin_mappings_preserve_loader_canonicalized_grippers(self):
        source = np.zeros((2, 16), dtype=np.float32)
        source[:, 6] = 1.0
        source[:, 14] = 1.0
        source[:, 7] = [0.0, 1.0]
        source[:, 15] = [1.0, 0.0]

        state = state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(source)
        action = state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(source)

        np.testing.assert_array_equal(state[:, 14:16], [[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(action[:, 18:20], [[0.0, 1.0], [1.0, 0.0]])

    def test_correction_width_validation_raises(self):
        with pytest.raises(ValueError, match="does not fit source group width"):
            dataclasses.replace(
                state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
                corrections={
                    "left_eef_position": state_action_spaces.GroupCorrection(
                        kind="quaternion", frame_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
                    )
                },
            )


class TestInterpolateLinear:
    """Tests for linear state_action_spaces."""

    def test_no_interpolation_needed(self):
        values = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]], dtype=np.float32)
        source_times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        target_times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        result = state_action_spaces.interpolate_linear_np(values, source_times, target_times)
        np.testing.assert_allclose(result, values, rtol=1e-5)

    def test_upsample_2x(self):
        values = np.array([[0.0], [2.0], [4.0]], dtype=np.float32)
        source_times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        target_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)
        result = state_action_spaces.interpolate_linear_np(values, source_times, target_times)
        expected = [[0.0], [1.0], [2.0], [3.0], [4.0]]
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_downsample_2x(self):
        values = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
        source_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)
        target_times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        result = state_action_spaces.interpolate_linear_np(values, source_times, target_times)
        expected = [[0.0], [2.0], [4.0]]
        np.testing.assert_allclose(result, expected, rtol=1e-5)


class TestInterpolateStep:
    """Tests for step interpolation (hold until next)."""

    def test_step_hold_value(self):
        values = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
        source_times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        target_times = np.array([0.0, 0.5, 0.99, 1.0, 1.5, 1.99, 2.0], dtype=np.float32)
        result = state_action_spaces.interpolate_step_np(values, source_times, target_times)
        expected = [[0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [0.0]]
        np.testing.assert_allclose(result, expected, rtol=1e-5)


class TestInterpolateSlerp:
    """Tests for SLERP quaternion state_action_spaces."""

    def test_identity_to_identity(self):
        # Two identity quaternions should interpolate to identity
        q_identity = [1.0, 0.0, 0.0, 0.0]
        values = np.array([q_identity, q_identity], dtype=np.float32)
        source_times = np.array([0.0, 1.0], dtype=np.float32)
        target_times = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        result = state_action_spaces.interpolate_slerp_np(values, source_times, target_times)
        np.testing.assert_allclose(result, [q_identity, q_identity, q_identity], rtol=1e-5)

    def test_90_degree_rotation(self):
        # Identity to 90-degree rotation around z-axis
        q_identity = [1.0, 0.0, 0.0, 0.0]
        # 90-degree rotation around z: [cos(45), 0, 0, sin(45)]
        q_90z = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
        values = np.array([q_identity, q_90z], dtype=np.float32)
        source_times = np.array([0.0, 1.0], dtype=np.float32)
        target_times = np.array([0.5], dtype=np.float32)
        result = state_action_spaces.interpolate_slerp_np(values, source_times, target_times)
        # At t=0.5, should be 45-degree rotation around z: [cos(22.5), 0, 0, sin(22.5)]
        expected_q = [np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8)]
        np.testing.assert_allclose(result[0], expected_q, rtol=1e-4)

    def test_quaternion_normalization(self):
        # Output quaternions should be normalized
        q1 = [1.0, 0.0, 0.0, 0.0]
        q2 = [0.0, 1.0, 0.0, 0.0]  # 180-degree rotation around x
        values = np.array([q1, q2], dtype=np.float32)
        source_times = np.array([0.0, 1.0], dtype=np.float32)
        target_times = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        result = state_action_spaces.interpolate_slerp_np(values, source_times, target_times)
        # Check all output quaternions are unit norm
        norms = np.linalg.norm(result, axis=1)
        np.testing.assert_allclose(norms, np.ones_like(norms), rtol=1e-5)


class TestInterpolateTrajectory:
    """Tests for full trajectory state_action_spaces."""

    def test_mixed_interpolation_types(self):
        # A trajectory with position (linear), gripper (step) and orientation (slerp) groups.
        spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=8,
            dimensions=(
                state_action_spaces.DimensionSpec("position", 0, 3, "linear", chunk_delta=True),
                state_action_spaces.DimensionSpec("gripper", 3, 4, "step", chunk_delta=True),
                state_action_spaces.DimensionSpec("orientation", 4, 8, "slerp", chunk_delta=False),
            ),
        )
        identity = [1.0, 0.0, 0.0, 0.0]
        quarter_turn_z = [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]
        eighth_turn_z = [np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8)]
        values = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, *identity],
                [1.0, 1.0, 1.0, 1.0, *quarter_turn_z],
                [2.0, 2.0, 2.0, 0.0, *quarter_turn_z],
            ],
            dtype=np.float32,
        )
        source_times = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        target_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float32)
        result = state_action_spaces.interpolate_trajectory_np(values, source_times, target_times, spec)

        # Position should be linearly interpolated
        np.testing.assert_allclose(
            result[:, :3], [[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1], [1.5, 1.5, 1.5], [2, 2, 2]], rtol=1e-5
        )
        # Gripper should use step interpolation (hold until next)
        np.testing.assert_allclose(result[:, 3], [0.0, 0.0, 1.0, 1.0, 0.0], rtol=1e-5)
        np.testing.assert_allclose(
            result[:, 4:8],
            [identity, eighth_turn_z, quarter_turn_z, quarter_turn_z, quarter_turn_z],
            atol=1e-5,
        )


def _rot6d_from_rotation(rotation: Rotation) -> np.ndarray:
    """First two columns of a rotation matrix, laid out as (r00, r10, r20, r01, r11, r21)."""
    matrix = rotation.as_matrix()
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


class TestRot6dToQuatXyzw:
    """Tests for `rot6d_to_quat_xyzw_np`."""

    def test_output_shape_and_unit_norm(self):
        rng = np.random.default_rng(11)
        rot6d = _rot6d_from_rotation(Rotation.random(4, random_state=rng)).astype(np.float32)
        quat = state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)
        assert quat.shape == (4, 4)
        assert quat.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=1e-6)

    def test_identity_rotation_is_unit_quat(self):
        # Identity matrix's first two columns are (1,0,0) and (0,1,0) → identity quaternion.
        rot6d = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        quat = state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)
        np.testing.assert_allclose(quat, [0.0, 0.0, 0.0, 1.0], atol=1e-7)

    def test_matches_scipy_from_matrix(self):
        # Recovered rotation must equal the source rotation (compare matrices to sidestep
        # the quaternion double-cover q ≡ -q).
        rng = np.random.default_rng(3)
        rotations = Rotation.random(16, random_state=rng)
        rot6d = _rot6d_from_rotation(rotations).astype(np.float32)
        recovered = Rotation.from_quat(state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)).as_matrix()
        np.testing.assert_allclose(recovered, rotations.as_matrix(), atol=1e-5)

    def test_gram_schmidt_recovers_rotation_from_non_orthonormal_input(self):
        # A non-unit, non-orthogonal column pair spanning the same plane must recover the same
        # rotation: scale the first column and shear the second along it.
        rotation = Rotation.from_euler("xyz", [0.4, -0.3, 1.1])
        column0, column1 = rotation.as_matrix()[:, 0], rotation.as_matrix()[:, 1]
        perturbed = np.concatenate([2.0 * column0, column1 + 0.5 * column0]).astype(np.float32)
        recovered = Rotation.from_quat(state_action_spaces.rot6d_to_quat_xyzw_np(perturbed)).as_matrix()
        np.testing.assert_allclose(recovered, rotation.as_matrix(), atol=1e-6)

    def test_preserves_leading_batch_dims(self):
        rng = np.random.default_rng(5)
        rot6d = _rot6d_from_rotation(Rotation.random(6, random_state=rng)).reshape(2, 3, 6).astype(np.float32)
        quat = state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)
        assert quat.shape == (2, 3, 4)

    def test_quaternion_round_trip_including_half_turns(self):
        rotations = Rotation.from_rotvec(
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [np.pi, 0.0, 0.0],
                    [0.0, np.pi, 0.0],
                    [0.0, 0.0, np.pi - 1e-8],
                ]
            )
        )
        rot6d = state_action_spaces.quat_xyzw_to_rot6d_np(rotations.as_quat())
        recovered = Rotation.from_quat(state_action_spaces.rot6d_to_quat_xyzw_np(rot6d))
        np.testing.assert_allclose(recovered.as_matrix(), rotations.as_matrix(), atol=1e-7)


class TestRot6dToQuatXyzwDegeneracyGuard:
    """`rot6d_to_quat_xyzw_np` fails fast on a degenerate column pair rather than returning a
    nonsense (or NaN) quaternion."""

    def test_zero_first_column_raises(self):
        rot6d = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        with pytest.raises(ValueError, match="first column"):
            state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)

    def test_collinear_columns_raise(self):
        rot6d = np.array([1.0, 0.0, 0.0, 2.0, 0.0, 0.0], dtype=np.float32)
        with pytest.raises(ValueError, match="second column"):
            state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)

    def test_near_collinear_columns_raise(self):
        # col1's component orthogonal to col0 is ~1e-9, well below the 1e-6 threshold.
        rot6d = np.array([1.0, 0.0, 0.0, 1.0, 1e-9, 0.0], dtype=np.float32)
        with pytest.raises(ValueError, match="second column"):
            state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)

    def test_batched_input_names_offending_flattened_index(self):
        good = _rot6d_from_rotation(Rotation.identity()).astype(np.float32)
        bad = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        batch = np.stack([good, good, bad])
        with pytest.raises(ValueError, match="index 2"):
            state_action_spaces.rot6d_to_quat_xyzw_np(batch)

    def test_rows_without_a_pose_are_not_degenerate_and_still_count_in_the_reported_index(self):
        good = _rot6d_from_rotation(Rotation.identity()).astype(np.float32)
        without_pose = np.full(6, np.nan, dtype=np.float32)
        bad = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

        quat = state_action_spaces.rot6d_to_quat_xyzw_np(np.stack([without_pose, good]))

        assert np.isnan(quat[0]).all()
        assert np.isfinite(quat[1]).all()
        with pytest.raises(ValueError, match="index 2"):
            state_action_spaces.rot6d_to_quat_xyzw_np(np.stack([without_pose, good, bad]))

    def test_well_conditioned_training_shaped_input_unaffected(self):
        """Training-side 6D is always encoded from a well-conditioned source quaternion via
        `quat_xyzw_to_rot6d_np`, so the guard never triggers on it."""
        rng = np.random.default_rng(21)
        rotations = Rotation.random(8, random_state=rng)
        rot6d = state_action_spaces.quat_xyzw_to_rot6d_np(rotations.as_quat()).astype(np.float32)
        quat = state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)
        assert quat.shape == (8, 4)
        np.testing.assert_allclose(Rotation.from_quat(quat).as_matrix(), rotations.as_matrix(), atol=1e-5)


class TestBimanualUnifiedMappings:
    """Tests for the single 20D action / 16D state bimanual EEF space."""

    def test_agibot_state_mapping_gather_is_identity(self):
        mapping = dataclasses.replace(state_action_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D, corrections={})
        rng = np.random.default_rng(2)
        x = rng.standard_normal(16).astype(np.float32)
        np.testing.assert_array_equal(x, mapping.apply_mapping_np(x))

    @pytest.mark.parametrize(
        ("mapping_name", "unified_dim"),
        [
            ("AGIBOT_ACTION_TO_BIMANUAL_EEF_20D", 20),
            ("AGIBOT_STATE_TO_BIMANUAL_EEF_16D", 16),
            ("ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D", 20),
            ("ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D", 16),
            ("XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D", 20),
            ("XARM_REAL_STATE_TO_BIMANUAL_EEF_16D", 16),
        ],
    )
    def test_mapping_mask_covers_the_whole_unified_space(self, mapping_name: str, unified_dim: int):
        assert getattr(state_action_spaces, mapping_name).get_action_mask().sum() == unified_dim

    def test_robocoin_quaternion_actions_become_rotation_6d(self):
        mapping = dataclasses.replace(state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D, corrections={})
        x = np.zeros(16, dtype=np.float32)
        x[0:3] = [1.0, 2.0, 3.0]
        x[3:7] = Rotation.from_euler("xyz", [0.2, -0.4, 0.7]).as_quat()
        x[7] = 0.25
        x[8:11] = [4.0, 5.0, 6.0]
        x[11:15] = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_quat()
        x[15] = 0.75
        y = mapping.apply_mapping_np(x)
        assert y.shape == (20,)
        np.testing.assert_array_equal(y[0:3], x[0:3])
        np.testing.assert_array_equal(y[3:6], x[8:11])
        np.testing.assert_allclose(
            Rotation.from_quat(state_action_spaces.rot6d_to_quat_xyzw_np(y[6:12])).as_matrix(),
            Rotation.from_quat(x[3:7]).as_matrix(),
        )
        np.testing.assert_allclose(
            Rotation.from_quat(state_action_spaces.rot6d_to_quat_xyzw_np(y[12:18])).as_matrix(),
            Rotation.from_quat(x[11:15]).as_matrix(),
        )
        np.testing.assert_array_equal(y[18:20], x[[7, 15]])
        np.testing.assert_allclose(mapping.apply_inverse_mapping_np(y), x, atol=1e-6)

    def test_robocoin_mapping_preserves_leading_dims(self):
        x = np.zeros((4, 30, 16), dtype=np.float32)
        x[..., 3:7] = [0.0, 0.0, 0.0, 1.0]
        x[..., 11:15] = [0.0, 0.0, 0.0, 1.0]
        y = state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(x)
        assert y.shape == (4, 30, 20)
        np.testing.assert_array_equal(y[..., 0], x[..., 0])

    def test_xarm_action_mapping_layout(self):
        # Positions carry an identity correction (no axis swap, metres), so they are reordered with values
        # intact; the orientation and gripper corrections are covered by the robot-model tests below.
        mapping = state_action_spaces.XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D
        x = np.zeros(16, dtype=np.float32)
        x[3:7] = [0.0, 0.0, 0.0, 1.0]
        x[11:15] = [0.0, 0.0, 0.0, 1.0]
        y = mapping.apply_mapping_np(x)
        assert y.shape == (20,)
        np.testing.assert_array_equal(y[0:3], x[0:3])  # left_pos (identity correction)
        np.testing.assert_array_equal(y[3:6], x[8:11])  # right_pos (identity correction)

    def test_xarm_state_mapping_layout(self):
        mapping = state_action_spaces.XARM_REAL_STATE_TO_BIMANUAL_EEF_16D
        x = np.arange(16, dtype=np.float32)
        y = mapping.apply_mapping_np(x)
        assert y.shape == (16,)
        np.testing.assert_array_equal(y[0:3], x[0:3])  # left_pos (identity correction)
        np.testing.assert_array_equal(y[3:6], x[8:11])  # right_pos (identity correction)

    def test_chunk_wise_delta_leaves_quaternion_blocks_untouched(self):
        quaternion_slices = ((3, 7), (11, 15))
        rng = np.random.default_rng(0)
        batch_size, action_horizon, action_dim = 2, 5, 16
        actions = rng.standard_normal((batch_size, action_horizon, action_dim)).astype(np.float32)
        state = rng.standard_normal((batch_size, action_dim)).astype(np.float32)

        delta = _transforms.chunk_wise_delta_actions(actions, state, state_action_spaces.YAM_EEF_ACTION_SPEC)

        assert delta.shape == actions.shape
        # Positions and grippers take the delta; a quaternion delta is not componentwise subtraction.
        chunk_delta_dims = state_action_spaces.YAM_EEF_ACTION_SPEC.get_chunk_delta_dims()
        quaternion_indices = {index for start, end in quaternion_slices for index in range(start, end)}
        assert {index for start, end in chunk_delta_dims for index in range(start, end)} == (
            set(range(action_dim)) - quaternion_indices
        )
        for start, end in quaternion_slices:
            np.testing.assert_array_equal(delta[..., start:end], actions[..., start:end])
        for start, end in chunk_delta_dims:
            np.testing.assert_array_equal(delta[..., start:end], actions[..., start:end] - state[:, None, start:end])


class TestScalarFirstQuaternionSourceGroups:
    """A scalar-first source quaternion must reach the unified space as the same rotation an xyzw
    source of the same layout does, and come back scalar-first on the inverse path."""

    orientation_groups = ("left_eef_orientation", "right_eef_orientation")
    state_mapping = dataclasses.replace(
        state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
        scalar_first_quaternion_source_groups=orientation_groups,
    )
    action_mapping = dataclasses.replace(
        state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D,
        scalar_first_quaternion_source_groups=orientation_groups,
    )

    @staticmethod
    def _paired_vectors(
        rng: np.random.Generator,
    ) -> tuple[at.Float[np.ndarray, "samples native_dim"], at.Float[np.ndarray, "samples native_dim"]]:
        """The same pair of poses packed with scalar-first and scalar-last quaternions."""
        scalar_first = rng.normal(size=(3, 16)).astype(np.float32)
        xyzw = scalar_first.copy()
        for start, end in ((3, 7), (11, 15)):
            quat_wxyz = Rotation.random(3, random_state=int(rng.integers(1 << 30))).as_quat()[:, [3, 0, 1, 2]]
            scalar_first[:, start:end] = quat_wxyz
            xyzw[:, start:end] = quat_wxyz[:, [1, 2, 3, 0]]
        scalar_first[:, [7, 15]] = xyzw[:, [7, 15]] = rng.uniform(0.0, 1.0, size=(3, 2))
        return scalar_first, xyzw

    def test_action_mapping_matches_the_xyzw_twin(self):
        scalar_first, xyzw = self._paired_vectors(np.random.default_rng(0))
        unified = self.action_mapping.apply_mapping_np(scalar_first)
        twin = state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(xyzw)
        np.testing.assert_allclose(unified, twin, atol=1e-6)

    @staticmethod
    def _assert_same_rotations(
        actual_xyzw: at.Float[np.ndarray, "*b 4"], expected_xyzw: at.Float[np.ndarray, "*b 4"]
    ) -> None:
        """q and -q are one rotation, and the frame correction may return either sign."""
        np.testing.assert_allclose(np.abs(np.sum(actual_xyzw * expected_xyzw, axis=-1)), 1.0, atol=1e-5)

    def test_state_mapping_round_trips_scalar_first(self):
        scalar_first, xyzw = self._paired_vectors(np.random.default_rng(1))
        mapping = self.state_mapping
        # Unified orientation slots hold xyzw; with the frame corrections stripped, the scalar-first
        # source must land there reordered and otherwise untouched.
        reorder_only = dataclasses.replace(mapping, corrections={}).apply_mapping_np(scalar_first)
        self._assert_same_rotations(reorder_only[:, 6:10], xyzw[:, 3:7])
        self._assert_same_rotations(reorder_only[:, 10:14], xyzw[:, 11:15])
        recovered = mapping.apply_inverse_mapping_np(mapping.apply_mapping_np(scalar_first))
        for start, end in ((3, 7), (11, 15)):
            self._assert_same_rotations(
                recovered[:, start:end][:, [1, 2, 3, 0]], scalar_first[:, start:end][:, [1, 2, 3, 0]]
            )
        non_quaternion = [index for index in range(16) if index not in (*range(3, 7), *range(11, 15))]
        np.testing.assert_allclose(recovered[:, non_quaternion], scalar_first[:, non_quaternion], atol=1e-6)

    def test_rejects_a_non_quaternion_group(self):
        with pytest.raises(ValueError, match="must be a 4D slerp group"):
            dataclasses.replace(
                self.state_mapping,
                scalar_first_quaternion_source_groups=("left_eef_position",),
            )

    def test_achieved_mapping_keeps_the_component_order(self):
        action_mapping = dataclasses.replace(self.action_mapping, target_representation="chunk_wise_delta")
        achieved = state_action_spaces.achieved_action_mapping(self.state_mapping, action_mapping)
        assert achieved.corrections == self.state_mapping.corrections
        assert achieved.target_representation == action_mapping.target_representation
        np.testing.assert_array_equal(achieved.get_action_mask(), action_mapping.get_action_mask())
        scalar_first, _ = self._paired_vectors(np.random.default_rng(3))
        np.testing.assert_allclose(
            achieved.apply_mapping_np(scalar_first),
            action_mapping.apply_mapping_np(scalar_first),
            atol=1e-6,
        )


class TestAchievedActionMapping:
    def test_beta_state_lands_in_action_groups_consistently_with_the_state_mapping(self):
        state_mapping = state_action_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D
        action_mapping = state_action_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D
        achieved_mapping = state_action_spaces.achieved_action_mapping(state_mapping, action_mapping)

        rng = np.random.default_rng(0)
        raw_state = rng.normal(size=(4, state_mapping.source_spec.total_dim)).astype(np.float32)
        for start, end in ((6, 10), (10, 14)):
            raw_state[:, start:end] /= np.linalg.norm(raw_state[:, start:end], axis=-1, keepdims=True)
        raw_state[:, 14:16] = rng.uniform(40.0, 120.0, size=(4, 2))

        achieved = achieved_mapping.apply_mapping_np(raw_state)
        unified_state = state_mapping.apply_mapping_np(raw_state)
        assert achieved.shape == (4, 20)
        np.testing.assert_allclose(achieved[:, 0:6], unified_state[:, 0:6])
        np.testing.assert_allclose(
            achieved[:, 6:12], state_action_spaces.quat_xyzw_to_rot6d_np(unified_state[:, 6:10]), atol=1e-6
        )
        np.testing.assert_allclose(
            achieved[:, 12:18], state_action_spaces.quat_xyzw_to_rot6d_np(unified_state[:, 10:14]), atol=1e-6
        )
        np.testing.assert_allclose(achieved[:, 18:20], unified_state[:, 14:16])
        assert achieved[:, 18:20].min() >= 0.0
        assert achieved[:, 18:20].max() <= 1.0
        np.testing.assert_array_equal(achieved_mapping.get_action_mask(), action_mapping.get_action_mask())

    def test_different_action_mask_is_rejected(self):
        state_mapping = state_action_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D
        partial_state_mapping = dataclasses.replace(
            state_mapping,
            dimension_mapping={
                name: span for name, span in state_mapping.dimension_mapping.items() if name != "right_gripper"
            },
            corrections={
                name: correction for name, correction in state_mapping.corrections.items() if name != "right_gripper"
            },
        )
        with pytest.raises(ValueError, match="different set of unified action groups"):
            state_action_spaces.achieved_action_mapping(
                partial_state_mapping, state_action_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D
            )

    def test_state_group_without_an_action_counterpart_is_rejected(self):
        state_spec = state_action_spaces.StateActionSpaceSpec(
            total_dim=3,
            dimensions=(state_action_spaces.DimensionSpec("base_velocity", 0, 3, "linear", chunk_delta=False),),
        )
        state_mapping = state_action_spaces.ActionSpaceMapping(
            source_spec=state_spec,
            target_spec=state_spec,
            dimension_mapping={"base_velocity": (0, 3)},
        )
        action_mapping = state_action_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D
        with pytest.raises(ValueError, match="base_velocity"):
            state_action_spaces.achieved_action_mapping(state_mapping, action_mapping)

    def test_commanded_action_groups_read_the_appended_action_row_through_the_action_corrections(self):
        state_mapping = state_action_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D
        action_mapping = state_action_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D
        achieved_mapping = state_action_spaces.achieved_action_mapping(state_mapping, action_mapping)
        mixed_mapping = state_action_spaces.achieved_action_mapping(
            state_mapping, action_mapping, commanded_action_groups=("left_gripper", "right_gripper")
        )

        rng = np.random.default_rng(1)
        raw_rows = []
        for source_spec in (state_mapping.source_spec, action_mapping.source_spec):
            raw = rng.normal(size=(4, source_spec.total_dim)).astype(np.float32)
            for dimension in source_spec.dimensions:
                group = raw[:, dimension.start_idx : dimension.end_idx]
                if dimension.interpolation_type == "slerp":
                    group /= np.linalg.norm(group, axis=-1, keepdims=True)
                elif "gripper" in dimension.name:
                    group[:] = rng.uniform(0.0, 120.0, size=group.shape)
            raw_rows.append(raw)
        raw_state, raw_action = raw_rows

        mixed = mixed_mapping.apply_mapping_np(np.concatenate([raw_state, raw_action], axis=-1))
        assert mixed_mapping.source_spec.total_dim == (
            state_mapping.source_spec.total_dim + action_mapping.source_spec.total_dim
        )
        np.testing.assert_allclose(mixed[:, :18], achieved_mapping.apply_mapping_np(raw_state)[:, :18], atol=1e-6)
        np.testing.assert_allclose(mixed[:, 18:20], action_mapping.apply_mapping_np(raw_action)[:, 18:20])
        assert not np.allclose(mixed[:, 18:20], achieved_mapping.apply_mapping_np(raw_state)[:, 18:20])
        np.testing.assert_array_equal(mixed_mapping.get_action_mask(), action_mapping.get_action_mask())

    def test_commanded_group_outside_the_unified_action_space_is_rejected(self):
        with pytest.raises(ValueError, match="not groups of the unified action space"):
            state_action_spaces.achieved_action_mapping(
                state_action_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D,
                state_action_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D,
                commanded_action_groups=("gripper",),
            )


# =============================================================================
# Gripper poses from robot models
# =============================================================================


def test_agibot_world_robot_model_orientation_is_the_gripper_axes_in_rep103():
    rotations = Rotation.random(3, random_state=0)
    source = np.zeros((3, 16), dtype=np.float64)
    source[:, 6:10] = rotations.as_quat()
    source[:, 10:14] = rotations.as_quat()
    source[:, 14:16] = -0.455

    unified = state_action_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(source)

    frame = np.asarray(state_action_spaces._AGIBOT_G2_FRAME_CORRECTION)
    expected = frame @ rotations.as_matrix() @ agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK
    for quaternion_slice in (slice(6, 10), slice(10, 14)):
        np.testing.assert_allclose(Rotation.from_quat(unified[:, quaternion_slice]).as_matrix(), expected, atol=1e-6)
    np.testing.assert_allclose(unified[:, 14:16], 0.5, atol=1e-6)


@pytest.mark.parametrize(
    ("link_eef_euler_xyz_degrees", "approach", "jaw", "up"),
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
        ((180.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
        ((0.0, 90.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
    ],
    ids=["pointing_up", "pointing_down_camera_forward", "pointing_forward_camera_down"],
)
def test_xarm_orientation_columns_are_the_link_eef_gripper_axes(link_eef_euler_xyz_degrees, approach, jaw, up):
    """xarm_real's gripper approaches along link_eef +z, opens along link_eef y (jaw = -y) and carries its wrist
    camera on link_eef +x, so the unified orientation's columns are those link_eef axes in the base frame."""
    link_eef_in_base = Rotation.from_euler("xyz", link_eef_euler_xyz_degrees, degrees=True)
    source = np.zeros((1, 16), dtype=np.float64)
    source[0, 3:7] = source[0, 11:15] = link_eef_in_base.as_quat()
    source[0, [7, 15]] = 400.0
    expected_gripper_axes = np.column_stack([approach, jaw, up])

    unified_state = state_action_spaces.XARM_REAL_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(source)[0]
    unified_action = state_action_spaces.XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(source)[0]

    for quaternion_slice in (slice(6, 10), slice(10, 14)):
        np.testing.assert_allclose(
            Rotation.from_quat(unified_state[quaternion_slice]).as_matrix(), expected_gripper_axes, atol=1e-6
        )
    for rot6d_slice in (slice(6, 12), slice(12, 18)):
        np.testing.assert_allclose(unified_action[rot6d_slice], (*approach, *jaw), atol=1e-6)


@pytest.mark.parametrize(
    ("mapping_name", "gripper_indices", "raw_open", "raw_closed"),
    [
        ("AGIBOT_STATE_TO_BIMANUAL_EEF_16D", [14, 15], 0.0, -0.91),
        ("AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D", [14, 15], 34.62, 122.19),
        ("AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D", [14, 15], 0.0, 1.0),
        ("YAM_STATE_TO_BIMANUAL_EEF_16D", [7, 15], 1.0, 0.0),
        ("XARM_REAL_STATE_TO_BIMANUAL_EEF_16D", [7, 15], 843.0, 80.0),
        ("XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D", [7, 15], 843.0, 80.0),
    ],
)
def test_robot_model_grippers_map_the_empirical_range_to_one_open(mapping_name, gripper_indices, raw_open, raw_closed):
    mapping = getattr(state_action_spaces, mapping_name)
    source = np.zeros((2, mapping.source_spec.total_dim), dtype=np.float64)
    quaternion_groups = [d for d in mapping.source_spec.dimensions if d.interpolation_type == "slerp"]
    for dimension in quaternion_groups:
        source[:, dimension.end_idx - 1] = 1.0
    source[0, gripper_indices] = raw_open
    source[1, gripper_indices] = raw_closed

    unified = mapping.apply_mapping_np(source)

    gripper_dims = [d for d in mapping.target_spec.dimensions if d.name.endswith("gripper")]
    for dimension in gripper_dims:
        np.testing.assert_allclose(unified[:, dimension.start_idx], [1.0, 0.0], atol=1e-6)


def test_rotation_conversions_pass_rows_without_a_pose_through_as_nan():
    quat = np.array([[0.0, 0.0, 0.0, 1.0], [np.nan, 0.0, 0.0, 1.0], [0.0, 0.0, np.sin(0.3), np.cos(0.3)]], np.float32)
    rot6d = state_action_spaces.quat_xyzw_to_rot6d_np(quat)
    assert rot6d.dtype == np.float32
    assert np.isnan(rot6d[1]).all()
    np.testing.assert_allclose(rot6d[0], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-6)

    back = state_action_spaces.rot6d_to_quat_xyzw_np(rot6d)
    assert np.isnan(back[1]).all()
    np.testing.assert_allclose(back[[0, 2]], quat[[0, 2]], atol=1e-6)

    all_blank = state_action_spaces.quat_xyzw_to_rot6d_np(np.full((2, 3, 4), np.nan, np.float32))
    assert all_blank.shape == (2, 3, 6)
    assert np.isnan(all_blank).all()


def test_a_mapping_passes_rows_without_a_pose_through_as_nan():
    mapping = state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D
    actions = np.zeros((2, mapping.source_spec.total_dim), dtype=np.float32)
    for dimension in mapping.source_spec.dimensions:
        if dimension.interpolation_type == "slerp":
            actions[:, dimension.end_idx - 1] = 1.0
    actions[1] = np.nan

    mapped = mapping.apply_mapping_np(actions)

    assert np.isfinite(mapped[0]).all()
    assert np.isnan(mapped[1]).all()


def test_arm_dimension_masks_split_the_unified_spaces_by_arm():
    for spec in (
        state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
        state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC,
    ):
        left, right = (spec.arm_dimension_mask(arm) for arm in state_action_spaces.ARMS)
        assert not (left & right).any()
        assert (left | right).all()
    state_left = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC.arm_dimension_mask("left")
    assert np.flatnonzero(state_left).tolist() == [0, 1, 2, 6, 7, 8, 9, 14]


def test_absent_arm_placeholder_is_a_finite_identity_pose():
    state_spec = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    action_spec = state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    state = np.full((3, 16), np.nan)
    actions = np.full((3, 4, 20), np.nan)

    filled_state = state_action_spaces.fill_absent_arms_np(state, state_spec, ("left",))
    filled_actions = state_action_spaces.fill_absent_arms_np(actions, action_spec, ("left",))

    np.testing.assert_array_equal(filled_state[:, 6:10], np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)))
    np.testing.assert_array_equal(filled_state[:, [0, 1, 2, 14]], 0.0)
    assert np.isnan(filled_state[:, state_spec.arm_dimension_mask("right")]).all()
    np.testing.assert_array_equal(filled_actions[..., 6:12], np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (3, 4, 1)))
    np.testing.assert_array_equal(filled_actions[..., [0, 1, 2, 18]], 0.0)
    assert np.isnan(state).all()


def test_single_arm_mappings_fill_only_the_right_slot():
    source = np.array([[0.4, -0.1, 0.2, 0.0, 0.0, 0.0, 1.0, 0.7]])

    state = state_action_spaces.SINGLE_ARM_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(source)
    actions = state_action_spaces.SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D.apply_mapping_np(source)

    state_spec = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    action_spec = state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    np.testing.assert_allclose(state[0, 3:6], [0.4, -0.1, 0.2])
    np.testing.assert_allclose(state[0, 10:14], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(state[0, 15], 0.7)
    np.testing.assert_allclose(actions[0, 12:18], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-12)
    for mapping, spec in (
        (state_action_spaces.SINGLE_ARM_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D, state_spec),
        (state_action_spaces.SINGLE_ARM_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D, action_spec),
    ):
        assert not mapping.get_action_mask()[spec.arm_dimension_mask("left")].any()


def test_identity_mapping_round_trips_a_joint_space():
    spec = state_action_spaces.YAM_JOINT_ACTION_SPEC
    mapping = state_action_spaces.identity_mapping(spec)
    joints = np.random.default_rng(0).uniform(-2.0, 2.0, size=(5, spec.total_dim)).astype(np.float32)

    np.testing.assert_array_equal(mapping.apply_mapping_np(joints), joints)
    np.testing.assert_array_equal(mapping.apply_inverse_mapping_np(joints), joints)
