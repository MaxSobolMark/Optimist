import ml_dtypes
import numpy as np
import pytest

import optimist_core.normalize as _normalize
import optimist_core.transforms as _transforms


def test_repack_transform():
    transform = _transforms.RepackTransform(
        structure={
            "a": {"b": "b/c"},
            "d": "e/f",
        }
    )
    item = {"b": {"c": 1}, "e": {"f": 2}}
    assert transform(item) == {"a": {"b": 1}, "d": 2}


@pytest.mark.parametrize(
    ("dataset_id", "expected"),
    [
        ("agibot/RichInteraction/Home/task_1/0_10", False),
        ("agibot/ImitationLearning/Home/task_1/0_10", True),
        ("robocoin/task_1", True),
    ],
)
def test_value_loss_mask_by_dataset_prefix(dataset_id, expected):
    data = {"dataset_id": dataset_id}
    transformed = _transforms.ValueLossMaskByDatasetPrefix(("agibot/RichInteraction/",))(data)

    assert bool(transformed["value_loss_mask"]) is expected
    assert "dataset_id" not in transformed


@pytest.mark.parametrize(
    ("dataset_id", "value_target_valid", "expected"),
    [
        ("robocoin/task_1", True, True),
        ("robocoin/task_1", False, False),
        ("agibot/RichInteraction/Home/task_1/0_10", True, False),
        ("agibot/RichInteraction/Home/task_1/0_10", False, False),
    ],
)
def test_value_loss_mask_combines_dataset_and_target_validity(dataset_id, value_target_valid, expected):
    data = {"dataset_id": dataset_id, "value_target_valid": np.asarray(value_target_valid)}
    transformed = _transforms.ValueLossMaskByDatasetPrefix(("agibot/RichInteraction/",))(data)

    assert bool(transformed["value_loss_mask"]) is expected
    assert "dataset_id" not in transformed
    assert "value_target_valid" not in transformed


def test_value_loss_mask_can_use_target_validity_without_dataset_prefixes():
    transformed = _transforms.ValueLossMaskByDatasetPrefix(())({"value_target_valid": np.zeros((), dtype=bool)})

    assert not bool(transformed["value_loss_mask"])


def test_require_finite_passes_finite_state_and_history():
    transform = _transforms.RequireFinite(("state", "state_history"))
    item = {"state": np.zeros(16, dtype=np.float32), "state_history": np.ones((15, 16), dtype=np.float32)}

    assert transform(item) is item


@pytest.mark.parametrize("key", ["state", "state_history"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_require_finite_raises_naming_the_key_and_dataset(key, bad_value):
    transform = _transforms.RequireFinite(("state", "state_history"))
    item = {"state": np.zeros(16, dtype=np.float32), "state_history": np.zeros((15, 16), dtype=np.float32)}
    item[key][..., 3] = bad_value
    item["dataset_id"] = "hifi_umi/part-0007"

    with pytest.raises(ValueError, match=rf"'{key}' holds .* non-finite .* 'hifi_umi/part-0007'"):
        transform(item)


def test_require_finite_needs_its_keys():
    with pytest.raises(KeyError):
        _transforms.RequireFinite(("state_history",))({"state": np.zeros(16, dtype=np.float32)})


def test_clip_expands_to_next_fields():
    # Bounds are configured only for the single-step keys; the next_ transition fields must inherit
    # them so all action/state fields are clipped identically.
    transform = _transforms.Clip({"state": (-5.0, 5.0), "actions": (-5.0, 5.0)})
    item = {
        "next_state": np.array([-30.0, 0.0, 30.0]),
        "next_actions": np.array([[-30.0, 0.0, 30.0]]),
    }
    result = transform(item)
    expected = np.array([-5.0, 0.0, 5.0])
    np.testing.assert_array_equal(result["next_state"], expected)
    np.testing.assert_array_equal(result["next_actions"][0], expected)


def test_chunk_wise_delta_actions():
    """Test ChunkWiseDeltaActions converts actions to delta relative to state."""
    import optimist_core.unified_state_action_spaces as state_action_spaces

    # Simple 2D action space with all dims having chunk_delta=True
    action_space = state_action_spaces.StateActionSpaceSpec(
        total_dim=2,
        dimensions=(state_action_spaces.DimensionSpec("position", 0, 2, "linear", chunk_delta=True),),
    )
    transform = _transforms.ChunkWiseDeltaActions(action_space=action_space)

    # Create test data: actions are absolute positions, state is current position
    # actions: [chunk_size, action_dim], state: [action_dim]
    item = {
        "state": np.array([1.0, 2.0]),
        "actions": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "video_conditioning_actions": np.array([[1.0, 2.0], [4.0, 6.0], [7.0, 10.0]]),
        "next_state": np.array([2.0, 3.0]),
        "next_actions": np.array([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]),
    }

    result = transform(item)

    # actions should be: actions - state
    # [[1, 2] - [1, 2], [3, 4] - [1, 2], [5, 6] - [1, 2]] = [[0, 0], [2, 2], [4, 4]]
    expected_actions = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
    np.testing.assert_allclose(result["actions"], expected_actions)
    np.testing.assert_allclose(result["video_conditioning_actions"], np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]]))

    # next_actions should be: next_actions - next_state
    # [[2, 3] - [2, 3], [4, 5] - [2, 3], [6, 7] - [2, 3]] = [[0, 0], [2, 2], [4, 4]]
    expected_next_actions = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
    np.testing.assert_allclose(result["next_actions"], expected_next_actions)


def test_chunk_wise_delta_rotation_6d_round_trip_across_180_degrees():
    from scipy.spatial.transform import Rotation

    import optimist_core.unified_state_action_spaces as spaces

    action_space = spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    state_space = spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    state = np.zeros(16, dtype=np.float64)
    state[6:10] = Rotation.from_euler("z", 170.0, degrees=True).as_quat()
    state[10:14] = Rotation.from_euler("x", 180.0, degrees=True).as_quat()
    state[14:16] = [0.2, 0.8]

    actions = np.zeros((5, 20), dtype=np.float64)
    left_rotations = Rotation.from_euler("z", np.array([170.0, 175.0, 180.0, 185.0, 190.0])[:, None], degrees=True)
    right_rotations = Rotation.from_euler("x", np.array([180.0, 181.0, 179.0, 180.0, 182.0])[:, None], degrees=True)
    actions[:, 6:12] = spaces.quat_xyzw_to_rot6d_np(left_rotations.as_quat())
    actions[:, 12:18] = spaces.quat_xyzw_to_rot6d_np(right_rotations.as_quat())
    actions[:, 18:20] = [0.4, 0.6]

    forward = _transforms.ChunkWiseDeltaActions(action_space=action_space, state_space=state_space)
    inverse = _transforms.InverseChunkWiseDeltaActions(action_space=action_space, state_space=state_space)
    delta = forward({"state": state.copy(), "actions": actions.copy()})["actions"]

    expected_left = left_rotations * Rotation.from_quat(state[6:10]).inv()
    recovered_left = Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(delta[:, 6:12]))
    np.testing.assert_allclose(recovered_left.as_matrix(), expected_left.as_matrix(), atol=1e-7)
    np.testing.assert_array_equal(delta[:, 18:20], actions[:, 18:20])

    absolute = inverse({"state": state.copy(), "actions": delta.copy()})["actions"]
    np.testing.assert_allclose(
        Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(absolute[:, 6:12])).as_matrix(),
        left_rotations.as_matrix(),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(absolute[:, 12:18])).as_matrix(),
        right_rotations.as_matrix(),
        atol=1e-7,
    )

    sign_flipped_state = state.copy()
    sign_flipped_state[6:10] *= -1.0
    sign_flipped_delta = forward({"state": sign_flipped_state, "actions": actions.copy()})["actions"]
    np.testing.assert_allclose(sign_flipped_delta[:, 6:12], delta[:, 6:12], atol=1e-7)


def _random_bimanual_poses(rng: np.random.Generator, num_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """A random unified 16D state and a `num_steps`-long absolute 20D action chunk."""
    from scipy.spatial.transform import Rotation

    import optimist_core.unified_state_action_spaces as spaces

    state = np.zeros(16, dtype=np.float64)
    state[0:6] = rng.uniform(-0.5, 0.5, size=6)
    state[6:10] = Rotation.random(random_state=rng).as_quat()
    state[10:14] = Rotation.random(random_state=rng).as_quat()
    state[14:16] = rng.uniform(0.0, 1.0, size=2)
    actions = np.zeros((num_steps, 20), dtype=np.float64)
    actions[:, 0:6] = rng.uniform(-0.5, 0.5, size=(num_steps, 6))
    actions[:, 6:12] = spaces.quat_xyzw_to_rot6d_np(Rotation.random(num_steps, random_state=rng).as_quat())
    actions[:, 12:18] = spaces.quat_xyzw_to_rot6d_np(Rotation.random(num_steps, random_state=rng).as_quat())
    actions[:, 18:20] = rng.uniform(0.0, 1.0, size=(num_steps, 2))
    return state, actions


def test_wrist_frame_chunk_delta_expresses_motion_in_the_start_wrist_frame():
    from scipy.spatial.transform import Rotation

    import optimist_core.unified_state_action_spaces as spaces

    action_space = spaces.UNIFIED_BIMANUAL_EEF_20D_WRIST_FRAME_ACTION_SPEC
    state_space = spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    state = np.zeros(16, dtype=np.float64)
    state[0:3] = [0.3, 0.2, 0.1]
    state[6:10] = Rotation.from_euler("z", 90.0, degrees=True).as_quat()
    state[10:14] = Rotation.identity().as_quat()
    actions = np.zeros((1, 20), dtype=np.float64)
    # The left gripper moves 5 cm along base +x and yaws a further 10 degrees about base z.
    actions[0, 0:3] = state[0:3] + np.array([0.05, 0.0, 0.0])
    actions[0, 6:12] = spaces.quat_xyzw_to_rot6d_np(Rotation.from_euler("z", 100.0, degrees=True).as_quat())
    actions[0, 12:18] = spaces.quat_xyzw_to_rot6d_np(Rotation.identity().as_quat())

    delta = _transforms.chunk_wise_delta_actions(actions, state, action_space, state_space)

    # Base +x is the wrist's -y once the wrist has yawed 90 degrees.
    np.testing.assert_allclose(delta[0, 0:3], [0.0, -0.05, 0.0], atol=1e-12)
    recovered_left = Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(delta[:, 6:12]))
    np.testing.assert_allclose(recovered_left.as_rotvec(), [[0.0, 0.0, np.deg2rad(10.0)]], atol=1e-12)


def test_wrist_frame_chunk_delta_round_trips_and_ignores_the_base_frame():
    from scipy.spatial.transform import Rotation

    import optimist_core.unified_state_action_spaces as spaces

    action_space = spaces.UNIFIED_BIMANUAL_EEF_20D_WRIST_FRAME_ACTION_SPEC
    state_space = spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    state, actions = _random_bimanual_poses(np.random.default_rng(0), num_steps=7)

    delta = _transforms.chunk_wise_delta_actions(actions, state, action_space, state_space)
    absolute = _transforms.inverse_chunk_wise_delta_actions(delta, state, action_space, state_space)
    np.testing.assert_allclose(absolute[:, 0:6], actions[:, 0:6], atol=1e-12)
    for rotation_slice in (slice(6, 12), slice(12, 18)):
        np.testing.assert_allclose(
            Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(absolute[:, rotation_slice])).as_matrix(),
            Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(actions[:, rotation_slice])).as_matrix(),
            atol=1e-12,
        )
    np.testing.assert_array_equal(delta[:, 18:20], actions[:, 18:20])

    # Re-expressing the whole scene in another base frame leaves wrist-frame deltas unchanged.
    base_change = Rotation.from_euler("xyz", [0.3, -1.1, 2.0])
    base_offset = np.array([1.0, -2.0, 0.5])
    moved_state = state.copy()
    moved_actions = actions.copy()
    for position_slice in (slice(0, 3), slice(3, 6)):
        moved_state[position_slice] = base_change.apply(state[position_slice]) + base_offset
        moved_actions[:, position_slice] = base_change.apply(actions[:, position_slice]) + base_offset
    for quaternion_slice in (slice(6, 10), slice(10, 14)):
        moved_state[quaternion_slice] = (base_change * Rotation.from_quat(state[quaternion_slice])).as_quat()
    for rotation_slice in (slice(6, 12), slice(12, 18)):
        rotations = Rotation.from_quat(spaces.rot6d_to_quat_xyzw_np(actions[:, rotation_slice]))
        moved_actions[:, rotation_slice] = spaces.quat_xyzw_to_rot6d_np((base_change * rotations).as_quat())

    moved_delta = _transforms.chunk_wise_delta_actions(moved_actions, moved_state, action_space, state_space)
    np.testing.assert_allclose(moved_delta, delta, atol=1e-10)
    base_frame_delta = _transforms.chunk_wise_delta_actions(
        actions, state, spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC, state_space
    )
    moved_base_frame_delta = _transforms.chunk_wise_delta_actions(
        moved_actions, moved_state, spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC, state_space
    )
    assert not np.allclose(moved_base_frame_delta, base_frame_delta, atol=1e-3)


def test_wrist_frame_chunk_delta_requires_a_matching_orientation_group():
    import optimist_core.unified_state_action_spaces as spaces

    action_space = spaces.StateActionSpaceSpec(
        total_dim=3,
        dimensions=(spaces.DimensionSpec("tool_position", 0, 3, "linear", chunk_delta=True),),
        chunk_delta_frame="wrist",
    )
    with pytest.raises(ValueError, match="tool_orientation"):
        _transforms.chunk_wise_delta_actions(np.zeros((2, 3)), np.zeros(3), action_space)


def test_chunk_wise_delta_is_nan_where_a_pose_was_not_recorded():
    from scipy.spatial.transform import Rotation

    import optimist_core.unified_state_action_spaces as spaces

    action_space = spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    state_space = spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    forward = _transforms.ChunkWiseDeltaActions(action_space=action_space, state_space=state_space)

    stateless = forward({"state": np.full(16, np.nan), "actions": np.full((5, 20), np.nan)})["actions"]
    assert np.isnan(stateless).all()

    state = np.zeros(16, dtype=np.float64)
    state[6:10] = Rotation.from_euler("z", 30.0, degrees=True).as_quat()
    state[10:14] = Rotation.from_euler("x", 20.0, degrees=True).as_quat()
    actions = np.zeros((5, 20), dtype=np.float64)
    actions[:, 6:12] = spaces.quat_xyzw_to_rot6d_np(Rotation.from_euler("z", 40.0, degrees=True).as_quat())
    actions[:, 12:18] = spaces.quat_xyzw_to_rot6d_np(Rotation.from_euler("x", 25.0, degrees=True).as_quat())
    recorded = forward({"state": state.copy(), "actions": actions.copy()})["actions"]

    # The left gripper's pose is missing from the state and the right gripper's from the last two actions.
    partly_recorded_state = state.copy()
    partly_recorded_state[6:10] = np.nan
    partly_recorded_actions = actions.copy()
    partly_recorded_actions[3:, 12:18] = np.nan
    delta = forward({"state": partly_recorded_state, "actions": partly_recorded_actions})["actions"]
    assert np.isnan(delta[:, 6:12]).all()
    np.testing.assert_array_equal(delta[:3, 12:18], recorded[:3, 12:18])
    assert np.isnan(delta[3:, 12:18]).all()
    np.testing.assert_array_equal(delta[:, 18:20], recorded[:, 18:20])

    zero_quaternion_state = state.copy()
    zero_quaternion_state[6:10] = 0.0
    with pytest.raises(ValueError, match="zero norm"):
        forward({"state": zero_quaternion_state, "actions": actions.copy()})


def test_inverse_chunk_wise_delta_actions_round_trip():
    """InverseChunkWiseDeltaActions should undo ChunkWiseDeltaActions on chunk_delta dims."""
    import optimist_core.unified_state_action_spaces as state_action_spaces

    # Mixed action space: dims [0:2] are chunk_delta, dim [2:3] is not.
    action_space = state_action_spaces.StateActionSpaceSpec(
        total_dim=3,
        dimensions=(
            state_action_spaces.DimensionSpec("position", 0, 2, "linear", chunk_delta=True),
            state_action_spaces.DimensionSpec("mode", 2, 3, "step", chunk_delta=False),
        ),
    )
    forward = _transforms.ChunkWiseDeltaActions(action_space=action_space)
    inverse = _transforms.InverseChunkWiseDeltaActions(action_space=action_space)

    state = np.array([1.0, 2.0, 99.0])
    actions = np.array([[1.5, 2.5, 7.0], [3.0, 4.0, 8.0], [5.0, 6.0, 9.0]])
    # ChunkWiseDeltaActions also mutates next_actions; provide matching fields.
    item = {
        "state": state.copy(),
        "actions": actions.copy(),
        "next_state": state.copy(),
        "next_actions": actions.copy(),
    }

    delta_item = forward(item)
    # Delta on chunk_delta dims, mode pass-through unchanged.
    np.testing.assert_allclose(delta_item["actions"][:, :2], actions[:, :2] - state[:2])
    np.testing.assert_allclose(delta_item["actions"][:, 2:3], actions[:, 2:3])

    # Inverse expects the (same) unnormalized state to be present.
    inverse_input = {"state": state.copy(), "actions": delta_item["actions"].copy()}
    absolute_item = inverse(inverse_input)
    np.testing.assert_allclose(absolute_item["actions"], actions)


def test_inverse_chunk_wise_delta_actions_adds_a_separate_reference_and_drops_it():
    """With `reference_key`, the deltas are added onto that reference, not the state, and the reference goes no
    further."""
    import optimist_core.unified_state_action_spaces as state_action_spaces

    joint_space = state_action_spaces.YAM_JOINT_ACTION_SPEC
    inverse = _transforms.InverseChunkWiseDeltaActions(
        action_space=joint_space, state_space=state_action_spaces.YAM_JOINT_STATE_SPEC, reference_key="reference"
    )
    joints = np.linspace(-1.0, 1.0, 14)
    deltas = np.tile(np.linspace(0.0, 0.3, 14), (3, 1))
    gripper_dims = [6, 13]
    arm_dims = [dim for dim in range(14) if dim not in gripper_dims]
    unified_state = np.full(16, 7.0)

    outputs = inverse({"actions": deltas.copy(), "reference": joints.copy(), "state": unified_state.copy()})

    np.testing.assert_allclose(outputs["actions"][:, arm_dims], deltas[:, arm_dims] + joints[arm_dims])
    np.testing.assert_allclose(outputs["actions"][:, gripper_dims], deltas[:, gripper_dims])
    assert "reference" not in outputs
    np.testing.assert_array_equal(outputs["state"], unified_state)


def test_inverse_chunk_wise_delta_actions_no_delta_dims_raises():
    import optimist_core.unified_state_action_spaces as state_action_spaces

    action_space = state_action_spaces.StateActionSpaceSpec(
        total_dim=1,
        dimensions=(state_action_spaces.DimensionSpec("mode", 0, 1, "step", chunk_delta=False),),
    )
    inverse = _transforms.InverseChunkWiseDeltaActions(action_space=action_space)
    with pytest.raises(ValueError, match="at least one dimension with chunk_delta=True"):
        inverse({"state": np.array([0.0]), "actions": np.array([[0.0]])})


def test_make_bool_mask():
    assert _transforms.make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
    assert _transforms.make_bool_mask(2, 0, 2) == (True, True, True, True)


def test_normalize_uses_dedicated_video_conditioning_action_stats():
    video_action_stats = _normalize.NormStats(
        mean=np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]),
        std=np.array([[2.0, 5.0], [4.0, 10.0], [5.0, 20.0], [10.0, 25.0]]),
    )
    video_actions = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    norm_stats = {"video_conditioning_actions": video_action_stats}

    normalized = _transforms.Normalize(norm_stats)({"video_conditioning_actions": video_actions})[
        "video_conditioning_actions"
    ]
    expected = (video_actions - video_action_stats.mean) / (video_action_stats.std + 1e-6)
    np.testing.assert_allclose(normalized, expected)

    restored = _transforms.Unnormalize(norm_stats)({"video_conditioning_actions": normalized})[
        "video_conditioning_actions"
    ]
    np.testing.assert_allclose(restored, video_actions)


def test_normalize_action_history_with_the_matching_action_step_stats():
    # Oldest-first history row `i` of three takes action step `2 - i`: step -1 reads step 0, step -3 reads step 2.
    action_stats = _normalize.NormStats(
        mean=np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]),
        std=np.array([[2.0, 5.0], [4.0, 10.0], [5.0, 20.0], [10.0, 25.0]]),
    )
    history = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    normalized = _transforms.Normalize({"actions": action_stats}, action_history_steps=3)({"action_history": history})[
        "action_history"
    ]
    rows = [2, 1, 0]
    expected = (history - action_stats.mean[rows]) / (action_stats.std[rows] + 1e-6)
    np.testing.assert_allclose(normalized, expected)
    with pytest.raises(ValueError, match="at least that many steps"):
        _transforms.Normalize({"actions": action_stats}, action_history_steps=5)


def test_chunk_wise_delta_makes_the_action_history_relative_to_the_current_state():
    import optimist_core.unified_state_action_spaces as state_action_spaces

    action_space = state_action_spaces.StateActionSpaceSpec(
        total_dim=2,
        dimensions=(state_action_spaces.DimensionSpec("position", 0, 2, "linear", chunk_delta=True),),
    )
    result = _transforms.ChunkWiseDeltaActions(action_space=action_space)(
        {"state": np.array([1.0, 2.0]), "action_history": np.array([[-1.0, 0.0], [1.0, 2.0]])}
    )
    np.testing.assert_allclose(result["action_history"], np.array([[-2.0, -2.0], [0.0, 0.0]]))


def test_chunk_wise_delta_subtracts_a_separate_reference_and_drops_it():
    import optimist_core.unified_state_action_spaces as state_action_spaces

    action_space = state_action_spaces.StateActionSpaceSpec(
        total_dim=3,
        dimensions=(
            state_action_spaces.DimensionSpec("joints", 0, 2, "linear", chunk_delta=True),
            state_action_spaces.DimensionSpec("gripper", 2, 3, "step", chunk_delta=False),
        ),
    )
    end_effector_state = np.full(16, 7.0)
    to_delta = _transforms.ChunkWiseDeltaActions(
        action_space=action_space, state_space=action_space, reference_key="chunk_delta_reference"
    )

    result = to_delta(
        {
            "state": end_effector_state,
            "chunk_delta_reference": np.array([1.0, 2.0, 0.5]),
            "actions": np.array([[1.5, 2.0, 0.9], [2.0, 4.0, 0.1]]),
            "action_history": np.array([[0.0, 2.0, 0.3]]),
        }
    )

    np.testing.assert_allclose(result["actions"], np.array([[0.5, 0.0, 0.9], [1.0, 2.0, 0.1]]))
    np.testing.assert_allclose(result["action_history"], np.array([[-1.0, 0.0, 0.3]]))
    np.testing.assert_array_equal(result["state"], end_effector_state)
    assert "chunk_delta_reference" not in result
    restored = _transforms.InverseChunkWiseDeltaActions(
        action_space=action_space, state_space=action_space, reference_key="chunk_delta_reference"
    )({"actions": result["actions"], "chunk_delta_reference": np.array([1.0, 2.0, 0.5])})
    np.testing.assert_allclose(restored["actions"], np.array([[1.5, 2.0, 0.9], [2.0, 4.0, 0.1]]))
    with pytest.raises(ValueError, match="no successor"):
        to_delta(
            {
                "chunk_delta_reference": np.zeros(3),
                "actions": np.zeros((2, 3)),
                "next_actions": np.zeros((2, 3)),
                "next_state": np.zeros(16),
            }
        )


def test_normalize_requires_full_horizon_video_conditioning_action_stats():
    video_actions = np.zeros((4, 2), dtype=np.float32)
    short_stats = _normalize.NormStats(mean=np.zeros((2, 2)), std=np.ones((2, 2)))

    with pytest.raises(ValueError, match="dedicated normalization statistics"):
        _transforms.Normalize({"actions": short_stats})({"video_conditioning_actions": video_actions})

    with pytest.raises(ValueError, match="never repeated across sequence positions"):
        _transforms.Normalize({"video_conditioning_actions": short_stats})(
            {"video_conditioning_actions": video_actions}
        )


def test_video_conditioning_actions_inherit_action_skip_dims():
    video_action_stats = _normalize.NormStats(
        mean=np.array([[1.0, 10.0], [2.0, 20.0]]),
        std=np.array([[2.0, 5.0], [4.0, 10.0]]),
    )
    video_actions = np.array([[3.0, 0.25], [6.0, 0.75]])

    normalized = _transforms.Normalize({"video_conditioning_actions": video_action_stats}, skip_dims={"actions": (1,)})(
        {"video_conditioning_actions": video_actions}
    )["video_conditioning_actions"]

    np.testing.assert_allclose(normalized[:, 0], np.array([1.0, 1.0]), rtol=1e-5)
    # A skipped dim is made a no-op by rewriting its stats to mean 0 / std 1, which still divides by
    # `Normalize`'s epsilon — so it comes back to within that epsilon, not bit-identical.
    np.testing.assert_allclose(normalized[:, 1], video_actions[:, 1], rtol=1e-5)


def test_normalize_and_unnormalize_next_state_actions_with_state_and_actions_stats():
    """next_state and next_actions are (un)normalized with the state and actions stats."""
    norm_stats = {
        "state": _normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([0.5, 1.0])),
        "actions": _normalize.NormStats(mean=np.array([3.0, 4.0]), std=np.array([1.5, 2.0])),
    }
    raw = {
        "state": np.array([1.5, 3.0]),
        "actions": np.array([[4.5, 6.0]]),
        "next_state": np.array([2.0, 4.0]),
        "next_actions": np.array([[6.0, 8.0]]),
    }
    expected_normalized = {
        "state": np.array([1.0, 1.0]),
        "actions": np.array([[1.0, 1.0]]),
        "next_state": np.array([2.0, 2.0]),
        "next_actions": np.array([[2.0, 2.0]]),
    }

    normalized = _transforms.Normalize(norm_stats)({key: value.copy() for key, value in raw.items()})
    unnormalized = _transforms.Unnormalize(norm_stats)(
        {key: value.copy() for key, value in expected_normalized.items()}
    )

    for key, raw_value in raw.items():
        np.testing.assert_allclose(normalized[key], expected_normalized[key], rtol=1e-5)
        np.testing.assert_allclose(unnormalized[key], raw_value, rtol=1e-5)


def test_normalize_explicit_next_stats_not_overwritten():
    """Verify that explicit next_state/next_actions stats are not overwritten."""
    norm_stats = {
        "state": _normalize.NormStats(mean=np.array([1.0]), std=np.array([0.5])),
        "next_state": _normalize.NormStats(mean=np.array([10.0]), std=np.array([5.0])),
    }
    transform = _transforms.Normalize(norm_stats)

    data = {
        "state": np.array([1.5]),
        "next_state": np.array([15.0]),
    }
    result = transform(data)

    # state uses its own stats: (1.5 - 1.0) / (0.5 + 1e-6) ≈ 1.0
    np.testing.assert_allclose(result["state"], np.array([1.0]), rtol=1e-5)
    # next_state uses its own explicit stats: (15.0 - 10.0) / (5.0 + 1e-6) ≈ 1.0
    np.testing.assert_allclose(result["next_state"], np.array([1.0]), rtol=1e-5)


def test_cast_raw_video_inputs_to_bfloat16():
    transform = _transforms.CastRawVideoInputs("bfloat16")
    data = {
        "observation_video": np.ones((3, 1, 4, 5), dtype=np.float32),
        "prediction_video": np.ones((3, 4, 4, 5), dtype=np.float32),
        "next_observation_video": np.ones((3, 1, 4, 5), dtype=np.float32),
        "actions": np.ones((2, 3), dtype=np.float32),
    }

    result = transform(data)

    for key in (
        "observation_video",
        "prediction_video",
        "next_observation_video",
    ):
        assert result[key].dtype == np.dtype(ml_dtypes.bfloat16)
    assert result["actions"].dtype == np.float32


def test_resize_images_stretch_fills_the_frame_and_pad_is_the_default():
    tile = np.full((224, 544, 3), 255, dtype=np.uint8)
    stretched = _transforms.ResizeImages(224, 224, mode="stretch")({"image": {"cam": tile}})["image"]["cam"]
    padded = _transforms.ResizeImages(224, 224)({"image": {"cam": tile}})["image"]["cam"]
    assert stretched.shape == (224, 224, 3)
    assert np.all(np.asarray(stretched) == 255)
    assert np.any(np.asarray(padded) == 0)


def test_resize_images_stretch_applies_to_next_image_and_rejects_unknown_mode():
    tile = np.zeros((10, 20, 3), dtype=np.uint8)
    result = _transforms.ResizeImages(8, 8, mode="stretch")({"image": {"a": tile}, "next_image": {"a": tile}})
    assert result["next_image"]["a"].shape == (8, 8, 3)
    unsupported_mode = "crop"
    with pytest.raises(ValueError, match="resize mode"):
        _transforms.ResizeImages(8, 8, mode=unsupported_mode)


# =============================================================================
# State history: `state_history` shares the state's normalization and clipping
# =============================================================================


def _legacy_normalized(values, mean, std, skipped_dims=()):
    mean = np.array(mean, dtype=np.float64)
    std = np.array(std, dtype=np.float64)
    for dim in skipped_dims:
        mean[dim] = 0.0
        std[dim] = 1.0
    return (values - mean) / (std + 1e-6)


@pytest.mark.parametrize("skipped_dims", [(), (0, 2)])
def test_samples_without_a_state_history_normalize_and_clip_exactly_as_before(skipped_dims):
    rng = np.random.default_rng(0)
    mean, std = rng.normal(size=4), rng.uniform(0.5, 2.0, size=4)
    action_mean, action_std = rng.normal(size=4), rng.uniform(0.5, 2.0, size=4)
    norm_stats = {
        "state": _normalize.NormStats(mean=mean, std=std),
        "actions": _normalize.NormStats(mean=action_mean, std=action_std),
    }
    raw = {
        "state": rng.normal(size=(3, 4)) * 4,
        "next_state": rng.normal(size=(3, 4)) * 4,
        "actions": rng.normal(size=(3, 2, 4)) * 4,
        "next_actions": rng.normal(size=(3, 2, 4)) * 4,
    }

    normalize = _transforms.Normalize(norm_stats, skip_dims={"state": skipped_dims} if skipped_dims else None)
    clip = _transforms.Clip({"state": (-1.0, 1.0), "actions": (-2.0, 2.0)})
    result = clip(normalize({key: value.copy() for key, value in raw.items()}))

    assert set(result) == set(raw)
    for key in ("state", "next_state"):
        expected = np.clip(_legacy_normalized(raw[key], mean, std, skipped_dims), -1.0, 1.0)
        np.testing.assert_array_equal(result[key], expected)
    for key in ("actions", "next_actions"):
        expected = np.clip(_legacy_normalized(raw[key], action_mean, action_std), -2.0, 2.0)
        np.testing.assert_array_equal(result[key], expected)


def test_per_dataset_normalization_without_a_state_history_is_unchanged():
    stats_by_dataset = {
        "a": {"state": _normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([0.5, 1.0]))},
        "b": {"state": _normalize.NormStats(mean=np.array([-1.0, 0.0]), std=np.array([2.0, 4.0]))},
    }
    state = np.arange(6, dtype=np.float64).reshape(3, 2)
    data = {"state": state.copy(), "next_state": state.copy(), "dataset_id": np.array(["a", "b", "a"])}

    result = _transforms.Normalize(None, per_dataset_norm_stats=stats_by_dataset)(data)

    assert set(result) == set(data)
    for row, dataset in enumerate(("a", "b", "a")):
        stats = stats_by_dataset[dataset]["state"]
        expected = _legacy_normalized(state[row], stats.mean, stats.std)
        np.testing.assert_array_equal(result["state"][row], expected)
        np.testing.assert_array_equal(result["next_state"][row], expected)


def test_state_history_rows_get_the_states_normalization_and_clipping():
    rng = np.random.default_rng(1)
    num_lags = 3
    norm_stats = {"state": _normalize.NormStats(mean=rng.normal(size=16), std=rng.uniform(0.5, 2.0, size=16))}
    skip_dims = {"state": (0, 1, 2, 14, 15)}
    normalize = _transforms.Normalize(norm_stats, skip_dims=skip_dims)
    clip = _transforms.Clip({"state": (-5.0, 5.0)})
    state = rng.normal(size=(4, 16)) * 6
    history = rng.normal(size=(4, num_lags, 16)) * 6
    history[..., list(skip_dims["state"])] = rng.uniform(-3.0, 3.0, size=(4, num_lags, 5))

    result = clip(normalize({"state": state.copy(), "state_history": history.copy()}))

    for lag_index in range(num_lags):
        expected = clip(normalize({"state": history[:, lag_index].copy()}))["state"]
        np.testing.assert_array_equal(result["state_history"][:, lag_index], expected)
    assert np.abs(result["state_history"]).max() == 5.0
    unclipped = normalize({"state": state.copy(), "state_history": history.copy()})["state_history"]
    np.testing.assert_allclose(
        unclipped[..., list(skip_dims["state"])], history[..., list(skip_dims["state"])] / (1.0 + 1e-6), rtol=1e-12
    )


def test_state_history_uses_its_datasets_state_statistics():
    stats_by_dataset = {
        "a": {"state": _normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([0.5, 1.0]))},
        "b": {"state": _normalize.NormStats(mean=np.array([-1.0, 0.0]), std=np.array([2.0, 4.0]))},
    }
    history = np.arange(12, dtype=np.float64).reshape(3, 2, 2)
    data = {"state": history[:, 0].copy(), "state_history": history.copy(), "dataset_id": np.array(["a", "b", "a"])}

    result = _transforms.Normalize(None, per_dataset_norm_stats=stats_by_dataset)(data)

    for row, dataset in enumerate(("a", "b", "a")):
        stats = stats_by_dataset[dataset]["state"]
        np.testing.assert_array_equal(
            result["state_history"][row], _legacy_normalized(history[row], stats.mean, stats.std)
        )


def test_explicit_state_history_statistics_and_bounds_are_not_overwritten():
    norm_stats = {
        "state": _normalize.NormStats(mean=np.array([1.0]), std=np.array([0.5])),
        "state_history": _normalize.NormStats(mean=np.array([10.0]), std=np.array([5.0])),
    }

    result = _transforms.Normalize(norm_stats)({"state": np.array([1.5]), "state_history": np.array([[15.0]])})

    np.testing.assert_allclose(result["state"], [1.0], rtol=1e-5)
    np.testing.assert_allclose(result["state_history"], [[1.0]], rtol=1e-5)
    assert _transforms.Clip({"state": (-5.0, 5.0)}).clip_bounds["state_history"] == (-5.0, 5.0)
    assert _transforms.Clip({"state": (-5.0, 5.0), "state_history": (-1.0, 1.0)}).clip_bounds["state_history"] == (
        -1.0,
        1.0,
    )


def _asymmetric_quantile_stats() -> _normalize.NormStats:
    """Four action dimensions: wide and asymmetric, narrow, one whose range is below the floor, and a constant."""
    return _normalize.NormStats(
        mean=np.zeros(4),
        std=np.ones(4),
        q01=np.array([-1.0, 0.5, 2.0, 3.0], dtype=np.float32),
        q99=np.array([3.0, 0.5 + 2.0**-8, 2.0 + 2.0**-10, 3.0], dtype=np.float32),
    )


def test_a_quantile_normalization_without_a_floor_is_the_original_formula_byte_for_byte():
    stats = _asymmetric_quantile_stats()
    actions = np.random.default_rng(0).uniform(-2.0, 4.0, size=(5, 4)).astype(np.float32)

    normalize = _transforms.Normalize({"actions": stats}, use_quantiles=True)
    unnormalize = _transforms.Unnormalize({"actions": stats}, use_quantiles=True)

    normalized = normalize({"actions": actions.copy()})["actions"]
    restored = unnormalize({"actions": normalized.copy()})["actions"]

    np.testing.assert_array_equal(normalized, (actions - stats.q01) / (stats.q99 - stats.q01 + 1e-6) * 2.0 - 1.0)
    np.testing.assert_array_equal(restored, (normalized + 1.0) / 2.0 * (stats.q99 - stats.q01 + 1e-6) + stats.q01)


def test_a_z_score_normalization_ignores_the_quantile_statistics_and_is_unchanged():
    stats = _normalize.NormStats(
        mean=np.array([1.0, -2.0], dtype=np.float32),
        std=np.array([2.0, 0.5], dtype=np.float32),
        q01=np.zeros(2, dtype=np.float32),
        q99=np.ones(2, dtype=np.float32),
    )
    actions = np.array([[0.5, 1.5], [3.0, -2.0]], dtype=np.float32)

    normalized = _transforms.Normalize({"actions": stats})({"actions": actions.copy()})["actions"]

    np.testing.assert_array_equal(normalized, (actions - stats.mean) / (stats.std + 1e-6))


def test_a_floored_quantile_normalization_centers_on_the_midpoint_and_floors_the_scale():
    stats = _asymmetric_quantile_stats()
    actions = np.random.default_rng(1).uniform(-2.0, 4.0, size=(5, 4)).astype(np.float32)

    normalize = _transforms.Normalize({"actions": stats}, use_quantiles=True, quantile_scale_floor=1e-3)
    normalized = normalize({"actions": actions.copy()})["actions"]

    center = (stats.q01.astype(np.float64) + stats.q99.astype(np.float64)) / 2.0
    scale = np.maximum((stats.q99.astype(np.float64) - stats.q01.astype(np.float64)) / 2.0, 1e-3)
    assert normalized.dtype == np.float32
    np.testing.assert_array_equal(normalized, ((actions - center) / scale).astype(np.float32))
    np.testing.assert_array_equal(scale, [2.0, 2.0**-9, 1e-3, 1e-3])
    np.testing.assert_allclose(normalized[:, 0], (actions[:, 0] - 1.0) / 2.0, rtol=1e-6)


def test_a_floored_quantile_normalization_is_the_identity_on_skipped_dimensions_and_inverts_exactly():
    stats = _asymmetric_quantile_stats()
    skip_dims = {"actions": (0, 2)}
    actions = np.random.default_rng(2).uniform(-2.0, 4.0, size=(5, 4)).astype(np.float32)
    normalize = _transforms.Normalize(
        {"actions": stats}, use_quantiles=True, skip_dims=skip_dims, quantile_scale_floor=1e-3
    )
    unnormalize = _transforms.Unnormalize(
        {"actions": stats}, use_quantiles=True, skip_dims=skip_dims, quantile_scale_floor=1e-3
    )

    normalized = normalize({"actions": actions.copy()})["actions"]
    restored = unnormalize({"actions": normalized.copy()})["actions"]

    np.testing.assert_array_equal(normalized[:, [0, 2]], actions[:, [0, 2]])
    np.testing.assert_array_equal(restored[:, [0, 2]], actions[:, [0, 2]])
    np.testing.assert_allclose(restored, actions, rtol=1e-5, atol=1e-6)
    assert restored.dtype == np.float32


def test_the_floor_applies_to_a_datasets_own_statistics_too():
    stats = _asymmetric_quantile_stats()
    other = _normalize.NormStats(mean=np.zeros(4), std=np.ones(4), q01=-np.ones(4), q99=np.ones(4))
    actions = np.random.default_rng(3).uniform(-2.0, 4.0, size=(2, 4)).astype(np.float32)
    data = {"actions": actions.copy(), "dataset_id": np.array(["first", "second"])}

    normalized = _transforms.Normalize(
        None,
        per_dataset_norm_stats={"first": {"actions": stats}, "second": {"actions": other}},
        use_quantiles=True,
        quantile_scale_floor=1e-3,
    )(data)["actions"]
    global_normalize = _transforms.Normalize({"actions": stats}, use_quantiles=True, quantile_scale_floor=1e-3)
    global_first = global_normalize({"actions": actions.copy()})["actions"]

    np.testing.assert_array_equal(normalized[0], global_first[0])
    np.testing.assert_array_equal(normalized[1], actions[1])


def test_a_quantile_scale_floor_needs_the_quantile_normalization():
    stats = _asymmetric_quantile_stats()

    for transform in (_transforms.Normalize, _transforms.Unnormalize):
        with pytest.raises(ValueError, match="needs use_quantiles=True"):
            transform({"actions": stats}, quantile_scale_floor=1e-3)


def test_unnormalize_inverts_a_normalized_state_history():
    norm_stats = {"state": _normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([0.5, 1.0]))}
    history = np.array([[[1.5, 3.0], [0.0, 5.0]]])

    normalized = _transforms.Normalize(norm_stats)({"state": history[:, 0].copy(), "state_history": history.copy()})
    restored = _transforms.Unnormalize(norm_stats)(normalized)

    np.testing.assert_allclose(restored["state_history"], history, rtol=1e-5)


def _strict_legacy_sample():
    return {
        "state": np.zeros((2, 3)),
        "next_state": np.zeros((2, 3)),
        "actions": np.zeros((2, 4, 3)),
        "next_actions": np.zeros((2, 4, 3)),
    }


def _strict_stats():
    return {
        "state": _normalize.NormStats(mean=np.zeros(3), std=np.ones(3)),
        "actions": _normalize.NormStats(mean=np.zeros(3), std=np.ones(3)),
    }


def test_strict_normalize_does_not_require_a_state_history_it_derived_the_statistics_of():
    normalize = _transforms.Normalize(_strict_stats(), strict=True)

    normalize(_strict_legacy_sample())

    with_history = normalize({**_strict_legacy_sample(), "state_history": np.ones((2, 2, 3))})
    assert with_history["state_history"].shape == (2, 2, 3)
    with pytest.raises(ValueError, match="next_state"):
        normalize({"state": np.zeros((2, 3)), "actions": np.zeros((2, 4, 3))})


def test_strict_normalize_still_requires_explicitly_configured_state_history_statistics():
    norm_stats = {**_strict_stats(), "state_history": _normalize.NormStats(mean=np.zeros(3), std=np.ones(3))}
    normalize = _transforms.Normalize(norm_stats, strict=True)

    with pytest.raises(ValueError, match="state_history"):
        normalize(_strict_legacy_sample())
    normalize({**_strict_legacy_sample(), "state_history": np.ones((2, 2, 3))})


def _per_dataset_batch(*dataset_ids: str, with_state_history: bool) -> dict:
    batch = {"state": np.zeros((len(dataset_ids), 3)), "dataset_id": np.array(dataset_ids)}
    if with_state_history:
        batch["state_history"] = np.full((len(dataset_ids), 2, 3), 15.0)
    return batch


def test_strict_per_dataset_normalize_does_not_require_a_state_history_it_derived_the_statistics_of():
    stats_by_dataset = {"a": _strict_stats(), "b": _strict_stats()}
    normalize = _transforms.Normalize(None, per_dataset_norm_stats=stats_by_dataset, strict=True)

    without_history = normalize(_per_dataset_batch("a", "b", with_state_history=False))

    assert "state_history" not in without_history
    with_history = normalize(_per_dataset_batch("a", "b", with_state_history=True))
    np.testing.assert_allclose(with_history["state_history"], 15.0 / (1.0 + 1e-6), rtol=1e-12)


def test_strict_per_dataset_normalize_requires_a_state_history_for_datasets_with_explicit_history_statistics():
    explicit_history_stats = _normalize.NormStats(mean=np.full(3, 10.0), std=np.full(3, 5.0))
    stats_by_dataset = {
        "explicit": {**_strict_stats(), "state_history": explicit_history_stats},
        "derived": _strict_stats(),
    }
    strict_normalize = _transforms.Normalize(None, per_dataset_norm_stats=stats_by_dataset, strict=True)

    strict_normalize(_per_dataset_batch("derived", with_state_history=False))
    for dataset_ids in (("explicit",), ("explicit", "derived")):
        with pytest.raises(ValueError, match="state_history"):
            strict_normalize(_per_dataset_batch(*dataset_ids, with_state_history=False))
    with_history = strict_normalize(_per_dataset_batch("explicit", "derived", with_state_history=True))
    np.testing.assert_allclose(with_history["state_history"][0], 1.0, rtol=1e-5)
    np.testing.assert_allclose(with_history["state_history"][1], 15.0 / (1.0 + 1e-6), rtol=1e-12)
    # Only strict mode insists on the history.
    _transforms.Normalize(None, per_dataset_norm_stats=stats_by_dataset)(
        _per_dataset_batch("explicit", with_state_history=False)
    )


def _latent_text_request(slots=(0, 0, 0, 0, 0, 1, 1)) -> dict:
    slot_masks = np.zeros((3, 8), dtype=bool)
    slot_masks[0, :3] = True
    slot_masks[1, 3:6] = True
    return {
        "text_embeddings": np.zeros((8, 4), dtype=np.float32),
        "text_embeddings_mask": slot_masks[0].copy(),
        "latent_text_masks": slot_masks,
        "latent_text_slots": np.asarray(slots, dtype=np.int32),
    }


def _latent_text_validator(**overrides) -> _transforms.ValidateLatentTextInputs:
    fields = {
        "num_slots": 3,
        "num_latents": 7,
        "num_history_latents": 3,
        "history_prompts": False,
        "prompts_per_sample": 2,
    }
    return _transforms.ValidateLatentTextInputs(**{**fields, **overrides})


def test_latent_text_validation_passes_a_well_formed_request_through():
    request = _latent_text_request()

    assert _latent_text_validator()(request) is request


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda request: request.pop("latent_text_slots"), "missing"),
        (lambda request: request.pop("latent_text_masks"), "missing"),
        (
            lambda request: request.update(latent_text_masks=request["latent_text_masks"][:2]),
            "latent_text_masks must be",
        ),
        (
            lambda request: request.update(latent_text_masks=request["latent_text_masks"].astype(np.float32)),
            "latent_text_masks must be",
        ),
        (lambda request: request.update(latent_text_slots=np.zeros(6, dtype=np.int32)), "latent_text_slots must be"),
        (lambda request: request.update(latent_text_slots=np.zeros(7, dtype=np.float32)), "latent_text_slots must be"),
        (lambda request: request.update(latent_text_slots=np.asarray([0, 0, 0, 0, 0, 1, 3])), "must lie in"),
        (lambda request: request.update(latent_text_slots=np.asarray([0, 0, 0, 0, 0, 1, -1])), "must lie in"),
        (lambda request: request.update(text_embeddings_mask=np.ones(8, dtype=bool)), "must equal"),
        (
            lambda request: request.update(text_embeddings_mask=np.ones(8, dtype=np.int32)),
            "text_embeddings_mask must be",
        ),
        (lambda request: request.update(latent_text_slots=np.asarray([0, 0, 0, 0, 0, 1, 2])), "select no text rows"),
        (lambda request: request.update(latent_text_slots=np.asarray([0, 1, 0, 0, 0, 1, 1])), "history latents"),
    ],
)
def test_latent_text_validation_rejects_malformed_requests(mutate, message):
    request = _latent_text_request()
    mutate(request)

    with pytest.raises(ValueError, match=message):
        _latent_text_validator()(request)


def test_latent_text_validation_follows_the_history_prompts_setting():
    history_reads_slot_1 = _latent_text_request(slots=(1, 1, 0, 0, 0, 1, 1))

    _latent_text_validator(history_prompts=True)(history_reads_slot_1)
    with pytest.raises(ValueError, match="history latents"):
        _latent_text_validator(history_prompts=False)(history_reads_slot_1)
    with pytest.raises(ValueError, match="history latents"):
        _latent_text_validator(history_prompts=True)(_latent_text_request(slots=(0, 0, 1, 0, 0, 1, 1)))


def test_latent_text_validation_bounds_the_prompts_the_prediction_latents_read():
    request = _latent_text_request(slots=(0, 0, 0, 0, 1, 2, 2))
    request["latent_text_masks"][2, 6] = True

    with pytest.raises(ValueError, match="more than the model allows"):
        _latent_text_validator(prompts_per_sample=2)(request)
    _latent_text_validator(prompts_per_sample=3)(request)


def test_zero_absent_arms_zeroes_only_the_absent_arm_of_every_field():
    import optimist_core.unified_state_action_spaces as state_action_spaces

    action_space = state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    state_space = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    rng = np.random.default_rng(0)
    data = {
        "arm_present": np.array([False, True]),
        "state": rng.normal(size=16).astype(np.float32),
        "next_state": rng.normal(size=16).astype(np.float32),
        "actions": rng.normal(size=(4, 20)).astype(np.float32),
        "action_history": rng.normal(size=(2, 20)).astype(np.float32),
        "video_conditioning_actions": rng.normal(size=(6, 20)).astype(np.float32),
    }
    original = {key: np.array(value, copy=True) for key, value in data.items()}

    out = _transforms.ZeroAbsentArms(action_space=action_space, state_space=state_space)(data)

    for key, spec in (
        ("state", state_space),
        ("next_state", state_space),
        ("actions", action_space),
        ("action_history", action_space),
        ("video_conditioning_actions", action_space),
    ):
        left = spec.arm_dimension_mask("left")
        np.testing.assert_array_equal(out[key][..., left], 0.0)
        np.testing.assert_array_equal(out[key][..., ~left], original[key][..., ~left])


def test_zero_absent_arms_leaves_samples_with_both_arms_unchanged():
    import optimist_core.unified_state_action_spaces as state_action_spaces

    actions = np.arange(40, dtype=np.float32).reshape(2, 20)
    data = {"arm_present": np.array([True, True]), "actions": actions.copy(), "state": np.ones(16, np.float32)}

    out = _transforms.ZeroAbsentArms(
        action_space=state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC,
        state_space=state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC,
    )(data)

    np.testing.assert_array_equal(out["actions"], actions)


def test_zero_absent_arms_requires_arm_present():
    import optimist_core.unified_state_action_spaces as state_action_spaces

    with pytest.raises(ValueError, match="arm_present"):
        _transforms.ZeroAbsentArms(action_space=state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC)(
            {"actions": np.zeros((2, 20), np.float32)}
        )


def _token_latent_text_request(slots=(0, 0, 0, 0, 0, 1, 1)) -> dict:
    """The request a server holds after packing the prompts' tokens and before it encodes them."""
    request = _latent_text_request(slots)
    request["text_token_ids"] = np.arange(8, dtype=np.int32)
    del request["text_embeddings"]
    return request


def test_latent_text_validation_checks_the_token_buffer_when_the_server_encodes_the_prompts():
    request = _token_latent_text_request()

    assert _latent_text_validator(text_key="text_token_ids")(request) is request
    with pytest.raises(ValueError, match=r"missing \['text_embeddings'\]"):
        _latent_text_validator()(request)
    with pytest.raises(ValueError, match=r"text_token_ids must be \[text_seq_len\], got shape \(8, 4\)"):
        _latent_text_validator(text_key="text_token_ids")({**request, "text_token_ids": np.zeros((8, 4))})
    with pytest.raises(ValueError, match=r"text_embeddings must be \[text_seq_len, dim\], got shape \(8,\)"):
        _latent_text_validator()({**_latent_text_request(), "text_embeddings": np.zeros(8)})


def test_latent_text_validation_still_pins_the_history_to_slot_zero_unless_one_shared_slot_is_allowed():
    history_reads_slot_1 = _latent_text_request(slots=(1, 1, 1, 0, 0, 1, 1))
    history_reads_slot_0 = _latent_text_request(slots=(0, 0, 0, 1, 1, 1, 1))
    history_reads_two_slots = _latent_text_request(slots=(1, 1, 0, 0, 0, 1, 1))

    with pytest.raises(ValueError, match="history latents must read slot 0"):
        _latent_text_validator()(history_reads_slot_1)
    _latent_text_validator()(history_reads_slot_0)
    relaxed = _latent_text_validator(history_reads_one_slot=True)
    relaxed(history_reads_slot_1)
    relaxed(history_reads_slot_0)
    with pytest.raises(ValueError, match="all read one slot"):
        relaxed(history_reads_two_slots)


def test_latent_text_validation_with_a_shared_history_slot_keeps_every_other_check():
    relaxed = _latent_text_validator(history_reads_one_slot=True)
    empty_slot_read = _latent_text_request(slots=(1, 1, 1, 0, 0, 1, 1))
    empty_slot_read["latent_text_masks"][1] = False
    three_prediction_prompts = _latent_text_request(slots=(1, 1, 1, 1, 2, 0, 1))
    three_prediction_prompts["latent_text_masks"][2, 6:] = True

    with pytest.raises(ValueError, match="select no text rows"):
        relaxed(empty_slot_read)
    with pytest.raises(ValueError, match="more than the model allows"):
        relaxed(three_prediction_prompts)
    with pytest.raises(ValueError, match="latent_text_slots must be"):
        relaxed(_latent_text_request(slots=(1, 1, 1)))


def test_a_shared_history_slot_contradicts_history_prompts():
    with pytest.raises(ValueError, match="contradicts"):
        _latent_text_validator(history_prompts=True, history_reads_one_slot=True)


def _slot_zero_validator(**overrides) -> _transforms.ValidateLatentTextInputs:
    return _latent_text_validator(
        history_reads_one_slot=True,
        prompts_per_sample=None,
        forbid_slot_zero_latents=True,
        plan_key="plan",
        **overrides,
    )


def _planned_request(slots, schedule_windows) -> dict:
    return {**_latent_text_request(slots), "plan": {"schedule_windows": schedule_windows}}


def test_slot_zero_stays_with_the_experts_under_a_schedule():
    request = _planned_request((1, 1, 1, 1, 1, 1, 1), schedule_windows=2)

    assert _slot_zero_validator()(request) is request


@pytest.mark.parametrize("slots", [(0, 0, 0, 1, 1, 1, 1), (1, 1, 1, 1, 1, 1, 0), (0, 0, 0, 0, 0, 0, 0)])
def test_a_latent_that_reads_slot_zero_under_a_schedule_is_refused(slots):
    with pytest.raises(ValueError, match="read slot 0, the text only the experts read"):
        _slot_zero_validator()(_planned_request(slots, schedule_windows=1))


@pytest.mark.parametrize("schedule_windows", [None, 0])
def test_without_a_schedule_every_latent_reads_slot_zero_by_design(schedule_windows):
    request = _planned_request((0,) * 7, schedule_windows)

    assert _slot_zero_validator()(request) is request


def test_the_slot_zero_check_needs_the_plan_the_prompt_transforms_leave():
    with pytest.raises(ValueError, match="carries no 'plan'"):
        _slot_zero_validator()(_latent_text_request((1, 1, 1, 1, 1, 1, 1)))
    with pytest.raises(ValueError, match="needs the plan_key"):
        _latent_text_validator(forbid_slot_zero_latents=True)


def test_slot_zero_readers_are_allowed_unless_the_check_is_on():
    request = _latent_text_request((0, 0, 0, 1, 1, 1, 1))
    request["plan"] = {"schedule_windows": 3}

    assert _latent_text_validator(history_reads_one_slot=True)(request) is request


def test_next_state_inherits_state_skip_dims_even_with_its_own_statistics():
    # Chunk-wise delta statistics carry a "next_state" entry of their own (`remap_chunk_delta_norm_stats`), which the
    # expansion to next fields leaves in place.
    state_stats = _normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([2.0, 4.0]))
    next_state_stats = _normalize.NormStats(mean=np.array([3.0, 5.0]), std=np.array([2.0, 5.0]))
    normalize = _transforms.Normalize({"state": state_stats, "next_state": next_state_stats}, skip_dims={"state": (1,)})
    normalized = normalize({"state": np.array([3.0, 0.25]), "next_state": np.array([5.0, 0.75])})
    np.testing.assert_allclose(normalized["state"], [1.0, 0.25], rtol=1e-5)
    np.testing.assert_allclose(normalized["next_state"], [1.0, 0.75], rtol=1e-5)
