import pytest

from optimist_data import agibot_beta_lerobot_dataset
from optimist_data.rolling_fragments import parquet as lerobot_parquet_contract


@pytest.mark.parametrize(
    ("dataset_class", "available", "expected"),
    [
        (
            "robocoin",
            {"timestamp", "observation.state", "action", "reward", "termination", "truncation", "task", "task_index"},
            ("action", "observation.state", "reward", "task", "task_index", "termination", "timestamp", "truncation"),
        ),
    ],
)
def test_rolling_fragment_parquet_columns(dataset_class, available, expected):
    available = {*available, "episode_index", "frame_index"}
    expected = tuple(sorted((*expected, "episode_index", "frame_index")))
    assert lerobot_parquet_contract.rolling_fragment_parquet_columns(dataset_class, available) == expected


def test_rolling_fragment_parquet_columns_rejects_unknown_dataset_class():
    with pytest.raises(ValueError, match="Unsupported rolling-fragment"):
        lerobot_parquet_contract.rolling_fragment_parquet_columns("unknown", {"action"})


def test_rolling_fragment_parquet_columns_rejects_missing_required_columns():
    with pytest.raises(ValueError, match=r"missing required columns.*observation.state"):
        lerobot_parquet_contract.rolling_fragment_parquet_columns(
            "xarm",
            {"action", "episode_index", "frame_index", "timestamp"},
        )


def test_human_1m_needs_its_head_pose_columns_instead_of_state_and_action():
    head_pose = ("observation.state.camera_position", "observation.state.camera_rotation")
    available = {"episode_index", "frame_index", "timestamp", "task_index", *head_pose}
    assert lerobot_parquet_contract.rolling_fragment_parquet_columns(
        "human_1m", available, extra_required_columns=head_pose
    ) == ("episode_index", "frame_index", *head_pose, "task_index", "timestamp")
    with pytest.raises(ValueError, match=r"missing required columns.*camera_rotation"):
        lerobot_parquet_contract.rolling_fragment_parquet_columns(
            "human_1m", available - {head_pose[1]}, extra_required_columns=head_pose
        )


@pytest.mark.parametrize(
    ("dataset_profile", "pose_columns"),
    [
        ("droid", ("observation.state.cartesian_position", "action.cartesian_position")),
        ("openneodata_single", ("observation.eef_pose", "action.eef_pose")),
    ],
)
def test_datasets_with_their_own_pose_columns_leave_out_state_and_action(dataset_profile, pose_columns):
    available = {
        "observation.state",
        "action",
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
        *pose_columns,
    }
    columns = lerobot_parquet_contract.rolling_fragment_parquet_columns(
        dataset_profile, available, extra_required_columns=pose_columns
    )
    assert set(columns) == available - {"observation.state", "action"}


@pytest.mark.parametrize(
    ("dataset_profile", "window_filter_columns"),
    [
        ("hifi_umi", ("valid.frame", "observation.state_valid")),
    ],
)
def test_handheld_gripper_datasets_read_state_action_and_their_window_filter_columns(
    dataset_profile, window_filter_columns
):
    available = {"observation.state", "action", "episode_index", "frame_index", "timestamp", *window_filter_columns}
    columns = lerobot_parquet_contract.rolling_fragment_parquet_columns(
        dataset_profile, available, extra_required_columns=window_filter_columns
    )
    assert set(columns) == available
    with pytest.raises(ValueError, match="missing required columns"):
        lerobot_parquet_contract.rolling_fragment_parquet_columns(
            dataset_profile, available - {window_filter_columns[0]}, extra_required_columns=window_filter_columns
        )


# xarm takes the same standard RL contract and is covered by the done-alias test below.
@pytest.mark.parametrize("dataset_profile", ["agibot_world", "fineart", "molmo_yam", "realsource", "robomind2"])
def test_flat_state_action_profiles_share_the_standard_rl_contract(dataset_profile):
    available = {"observation.state", "action", "episode_index", "frame_index", "reward", "is_last", "timestamp"}
    assert lerobot_parquet_contract.rolling_fragment_parquet_columns(dataset_profile, available) == (
        "action",
        "episode_index",
        "frame_index",
        "is_last",
        "observation.state",
        "reward",
        "timestamp",
    )


def test_done_alias_selection_matches_runtime_precedence():
    available = {
        "action",
        "episode_index",
        "frame_index",
        "is_last",
        "observation.state",
        "terminal",
        "termination",
        "timestamp",
        "truncated",
    }
    assert lerobot_parquet_contract.rolling_fragment_parquet_columns("xarm", available) == (
        "action",
        "episode_index",
        "frame_index",
        "observation.state",
        "termination",
        "timestamp",
        "truncated",
    )


def test_agibot_beta_contract_tracks_runtime_structured_columns():
    structured_columns = {
        *agibot_beta_lerobot_dataset.STATE_COLUMNS,
        *agibot_beta_lerobot_dataset.ACTION_COLUMNS,
    }
    available = {*structured_columns, "episode_index", "frame_index", "timestamp"}
    assert (
        set(
            lerobot_parquet_contract.rolling_fragment_parquet_columns(
                "agibot_beta", available, extra_required_columns=structured_columns
            )
        )
        == available
    )
    with pytest.raises(ValueError, match=r"actions\.end\.position"):
        lerobot_parquet_contract.rolling_fragment_parquet_columns(
            "agibot_beta", available - {"actions.end.position"}, extra_required_columns=structured_columns
        )


def test_molmo_yam_projection_needs_no_stored_reward_or_done():
    available = {"observation.state", "action", "episode_index", "frame_index", "timestamp", "unused_sensor"}
    projection = lerobot_parquet_contract.rolling_fragment_parquet_columns("molmo_yam", available)
    assert projection == ("action", "episode_index", "frame_index", "observation.state", "timestamp")
    with pytest.raises(ValueError, match=r"missing required columns.*action"):
        lerobot_parquet_contract.rolling_fragment_parquet_columns("molmo_yam", available - {"action"})
