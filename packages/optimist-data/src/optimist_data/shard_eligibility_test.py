import dataclasses
import hashlib
import json
import struct

from etils import epath
import numpy as np
import pytest

from optimist_core import agibot_g1_kinematics
from optimist_core import agilex_aloha_kinematics
from optimist_core import unified_state_action_spaces
from optimist_core import yam_kinematics
from optimist_data import agibot_beta_lerobot_dataset
from optimist_data import fineart_lerobot_dataset
from optimist_data import hifi_umi_lerobot_dataset
from optimist_data import robocoin_lerobot_dataset
from optimist_data import shard_eligibility

_SOURCE_FINGERPRINT = "a" * 64
_ACTION_HORIZON = 4


@dataclasses.dataclass(frozen=True)
class _StubSpec:
    repo_id: str = "org/repo"
    root: str | None = "gs://bucket/repo"
    keep_episode_indices: tuple[int, ...] | None = None
    row_rate_hz: float | None = None
    commanded_action_delay_s: float | None = None


@dataclasses.dataclass
class _StubMotionFilter:
    window_seconds: float = 1.0


def _beta_motion_filter(**fields) -> agibot_beta_lerobot_dataset.AgiBotBetaCameraMotionFilter:
    return agibot_beta_lerobot_dataset.AgiBotBetaCameraMotionFilter(
        base_linear_velocity_threshold=0.005,
        waist_position_range_threshold=0.05,
        window_seconds=3.0,
        history_seconds=1.5,
        **fields,
    )


@dataclasses.dataclass
class _StubImageView:
    offsets: tuple[float, ...] = (0.0,)


@dataclasses.dataclass
class _StubConfig:
    lerobot_dataset_class: str | None = "robocoin"
    lerobot_datasets: tuple[_StubSpec, ...] | None = (_StubSpec(),)
    max_num_demos: int | None = None
    start_stride: int = 1
    rl_mode: bool = True

    skip_subtask_instructions: tuple[str, ...] = ()
    keep_subtask_instructions: tuple[str, ...] = ()
    max_episode_length_seconds: float | None = None
    static_clip_filter: object | None = None
    achieved_actions: bool = False
    commanded_action_groups: tuple[str, ...] = ()
    robocoin_filter_30fps_only: bool = True
    robocoin_right_base_placement: object | None = None
    agibot_camera_motion_filter: object | None = None
    agibot_drop_frames_without_future_terminal_label: bool = False
    agibot_beta_camera_motion_filter: object | None = None
    agibot_beta_drop_frames_without_future_terminal_label: bool = True
    molmo_yam_terminal_offset_seconds: float = 0.0
    molmo_yam_use_episode_terminal_frames: bool = False
    molmo_yam_use_annotated_prompts: bool = False
    molmo_yam_prompt_overrides: tuple[tuple[str, str], ...] = ()
    molmo_yam_apply_forward_kinematics: bool = False
    molmo_yam_calibrate_mount_from_ee_pose: bool = False
    molmo_yam_episode_calibration_table_path: str | None = None
    molmo_yam_episode_calibration_table_statuses: tuple[str, ...] = ()
    molmo_yam_right_base_spacing_m: float | None = None
    molmo_yam_joint_space_actions: bool = False
    abc_subtask_prompts: bool = False
    fineart_arm_placement: str = "estimated"
    state_history_lag_seconds: tuple[float, ...] = ()
    state_history_lag_rounding: str = "exact"
    image_views: tuple[_StubImageView, ...] = ()


def _episode_ranges(num_episodes: int, episode_length: int = 10) -> tuple[tuple[int, int], ...]:
    return tuple(
        (episode_position * episode_length, (episode_position + 1) * episode_length)
        for episode_position in range(num_episodes)
    )


def _assert_starts(actual, expected) -> None:
    assert set(actual) == set(expected)
    for episode_position, expected_indices in expected.items():
        np.testing.assert_array_equal(actual[episode_position], expected_indices)


def _metadata_and_blob(root: epath.Path) -> tuple[dict, epath.Path]:
    metadata_path = next(root.glob("*.json"))
    metadata = json.loads(metadata_path.read_text())
    return metadata, root / metadata["blob_filename"]


@pytest.mark.parametrize("instruction_field", ["skip_subtask_instructions", "keep_subtask_instructions"])
def test_hash_is_order_invariant_over_instruction_lists(instruction_field):
    a = _StubConfig(**{instruction_field: ("pour tea", "wipe table")})
    b = _StubConfig(**{instruction_field: ("wipe table", "pour tea")})
    assert shard_eligibility.config_hash(a, action_horizon=_ACTION_HORIZON) == shard_eligibility.config_hash(
        b, action_horizon=_ACTION_HORIZON
    )


@pytest.mark.parametrize(
    "replacement",
    [
        {"lerobot_dataset_class": "agibot_world"},
        {"lerobot_datasets": (_StubSpec(root="gs://other/repo"),)},
        {"lerobot_datasets": (_StubSpec(keep_episode_indices=(0, 2)),)},
        {"lerobot_datasets": (_StubSpec(row_rate_hz=14.2),)},
        {"lerobot_datasets": (_StubSpec(commanded_action_delay_s=0.08),)},
        {"max_num_demos": 10},
        {"start_stride": 2},
        {"rl_mode": False},
        {"skip_subtask_instructions": ("x", "y")},
        {"keep_subtask_instructions": ("x", "y")},
        {"max_episode_length_seconds": 60.0},
        {"static_clip_filter": _StubMotionFilter()},
        {"achieved_actions": True},
        {"commanded_action_groups": ("left_gripper",)},
        {"robocoin_filter_30fps_only": False},
        {"agibot_camera_motion_filter": _StubMotionFilter()},
        {"agibot_drop_frames_without_future_terminal_label": True},
        {"agibot_beta_camera_motion_filter": _beta_motion_filter()},
        {"agibot_beta_drop_frames_without_future_terminal_label": False},
        {"molmo_yam_terminal_offset_seconds": 4.0},
        {"molmo_yam_use_episode_terminal_frames": True},
        {"molmo_yam_use_annotated_prompts": True},
        {"molmo_yam_prompt_overrides": (("old", "new"),)},
        {"abc_subtask_prompts": True},
    ],
)
def test_hash_changes_with_each_eligibility_field(replacement):
    base = _StubConfig(
        skip_subtask_instructions=("x",),
        max_episode_length_seconds=120.0,
    )
    assert shard_eligibility.config_hash(
        dataclasses.replace(base, **replacement), action_horizon=_ACTION_HORIZON
    ) != shard_eligibility.config_hash(base, action_horizon=_ACTION_HORIZON)


def _set_beta_grasp_point(monkeypatch, grasp_point_in_link7: tuple[float, float, float]) -> None:
    monkeypatch.setitem(
        agibot_g1_kinematics.GRASP_POINT_IN_LINK7,
        agibot_beta_lerobot_dataset.BETA_GRIPPER_MODEL,
        np.array(grasp_point_in_link7, dtype=np.float64),
    )


def test_beta_hash_changes_with_the_grasp_point_the_static_clip_filter_measures(monkeypatch):
    config = _StubConfig(lerobot_dataset_class="agibot_beta")

    def config_hash(grasp_point_in_link7: tuple[float, float, float]) -> str:
        _set_beta_grasp_point(monkeypatch, grasp_point_in_link7)
        return shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)

    assert config_hash((0.0, 0.0, 0.209)) != config_hash((0.0, 0.0, 0.194))
    assert config_hash((0.0, 0.0, 0.209)) != config_hash((0.0, 0.0, 0.1))
    assert config_hash((0.0, 0.0, 0.209)) == config_hash((0.0, 0.0, 0.209))


def test_beta_signature_names_its_grasp_point_unless_it_is_the_legacy_one(monkeypatch):
    config = _StubConfig(lerobot_dataset_class="agibot_beta")

    _set_beta_grasp_point(monkeypatch, (0.0, 0.0, 0.209))
    signature = shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)
    assert signature["agibot_beta_grasp_point_in_link7"] == [0.0, 0.0, 0.209]

    _set_beta_grasp_point(monkeypatch, (0.0, 0.0, 0.1))
    signature = shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)
    assert "agibot_beta_grasp_point_in_link7" not in signature


def _beta_filter_signature(motion_filter) -> dict:
    config = _StubConfig(lerobot_dataset_class="agibot_beta", agibot_beta_camera_motion_filter=motion_filter)
    return shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)[
        "agibot_beta_camera_motion_filter"
    ]


def test_beta_signature_names_a_filter_without_the_glitch_checks_by_the_fields_it_always_had():
    assert _beta_filter_signature(_beta_motion_filter()) == {
        "base_linear_velocity_threshold": 0.005,
        "waist_position_range_threshold": 0.05,
        "window_seconds": 3.0,
        "head_position_range_threshold": 0.05,
        "base_position_range_threshold": 0.02,
        "base_yaw_range_threshold": 0.01,
        "drop_episode_on_any_camera_motion": False,
        "history_seconds": 1.5,
    }


def test_beta_signature_names_the_glitch_checks_a_filter_runs():
    lift_only = _beta_filter_signature(_beta_motion_filter(lift_median_filter_frames=15))
    spikes_only = _beta_filter_signature(_beta_motion_filter(end_height_spike_threshold_meters=0.03))

    assert lift_only["lift_median_filter_frames"] == 15
    assert "end_height_spike_threshold_meters" not in lift_only
    assert spikes_only["end_height_spike_threshold_meters"] == 0.03
    assert "end_height_spike_median_frames" not in spikes_only
    assert "lift_median_filter_frames" not in spikes_only


@pytest.mark.parametrize(
    "glitch_fields",
    [
        {"lift_median_filter_frames": 15},
        {"lift_median_filter_frames": 9},
        {"end_height_spike_threshold_meters": 0.03},
        {"end_height_spike_threshold_meters": 0.05},
        {"end_height_spike_threshold_meters": 0.03, "end_height_spike_median_frames": 9},
    ],
)
def test_beta_hash_changes_with_each_glitch_check_setting(glitch_fields):
    plain = _StubConfig(lerobot_dataset_class="agibot_beta", agibot_beta_camera_motion_filter=_beta_motion_filter())
    with_glitch_checks = dataclasses.replace(
        plain, agibot_beta_camera_motion_filter=_beta_motion_filter(**glitch_fields)
    )

    assert shard_eligibility.config_hash(
        with_glitch_checks, action_horizon=_ACTION_HORIZON
    ) != shard_eligibility.config_hash(plain, action_horizon=_ACTION_HORIZON)


def test_hash_of_other_loaders_ignores_beta_grasp_point(monkeypatch):
    config = _StubConfig(lerobot_dataset_class="robocoin")

    _set_beta_grasp_point(monkeypatch, (0.0, 0.0, 0.209))
    with_new_point = shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)
    signature = shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)
    _set_beta_grasp_point(monkeypatch, (0.0, 0.0, 0.1))
    with_legacy_point = shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)

    assert with_new_point == with_legacy_point
    assert "agibot_beta_grasp_point_in_link7" not in signature


def test_a_caller_of_applied_arm_geometry_must_say_the_fineart_placement_and_the_robomind2_setups():
    with pytest.raises(TypeError, match="fineart_arm_placement"):
        shard_eligibility.applied_arm_geometry("fineart", robomind2_setups=())
    with pytest.raises(TypeError, match="robomind2_setups"):
        shard_eligibility.applied_arm_geometry("robomind2", fineart_arm_placement="estimated")


def test_hash_changes_with_the_audited_fineart_arm_placement_and_omits_the_default():
    default = _StubConfig(lerobot_dataset_class="fineart")
    audited = dataclasses.replace(default, fineart_arm_placement="audited")

    default_signature = shard_eligibility._eligibility_config_signature(default, action_horizon=_ACTION_HORIZON)
    audited_signature = shard_eligibility._eligibility_config_signature(audited, action_horizon=_ACTION_HORIZON)

    assert "fineart_arm_placement" not in default_signature
    assert audited_signature["fineart_arm_placement"] == "audited"
    assert shard_eligibility.config_hash(audited, action_horizon=_ACTION_HORIZON) != shard_eligibility.config_hash(
        default, action_horizon=_ACTION_HORIZON
    )


def test_hash_ignores_the_fineart_arm_placement_of_other_loaders():
    default = _StubConfig(lerobot_dataset_class="robomind2")
    audited = dataclasses.replace(default, fineart_arm_placement="audited")

    assert shard_eligibility.config_hash(audited, action_horizon=_ACTION_HORIZON) == shard_eligibility.config_hash(
        default, action_horizon=_ACTION_HORIZON
    )


_LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE = (0.935, 0.008, 0.0)
_LEGACY_TROSSEN_GRASP_POINT = (0.148, 0.0, 0.0)
_LEGACY_AGILEX_GRASP_POINT = (0.0, 0.0, 0.1317)
_MOVED_AGILEX_GRASP_POINT = (0.0, 0.0, 0.13503)


def _set_fineart_geometry(monkeypatch, right_base_in_left_base: tuple, grasp_point_in_link6: tuple) -> None:
    monkeypatch.setattr(fineart_lerobot_dataset, "AUDITED_RIGHT_BASE_IN_LEFT_BASE_M", right_base_in_left_base)
    monkeypatch.setattr(unified_state_action_spaces, "TROSSEN_WXAI_GRASP_POINT_IN_LINK6", grasp_point_in_link6)


def _fineart_signature(monkeypatch, arm_placement: str, right_base_in_left_base: tuple, grasp_point: tuple) -> dict:
    _set_fineart_geometry(monkeypatch, right_base_in_left_base, grasp_point)
    config = _StubConfig(lerobot_dataset_class="fineart", fineart_arm_placement=arm_placement)
    return shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)


def test_fineart_signature_names_its_applied_geometry_unless_it_is_the_legacy_one(monkeypatch):
    legacy = _fineart_signature(
        monkeypatch, "audited", _LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, _LEGACY_TROSSEN_GRASP_POINT
    )
    assert "fineart_audited_right_base_in_left_base_m" not in legacy
    assert "trossen_wxai_grasp_point_in_link6" not in legacy

    moved_right_base = _fineart_signature(monkeypatch, "audited", (0.915, 0.0, 0.0), _LEGACY_TROSSEN_GRASP_POINT)
    assert moved_right_base["fineart_audited_right_base_in_left_base_m"] == [0.915, 0.0, 0.0]
    assert "trossen_wxai_grasp_point_in_link6" not in moved_right_base

    moved_grasp_point = _fineart_signature(
        monkeypatch, "audited", _LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, (0.156062, 0.0, 0.0)
    )
    assert moved_grasp_point["trossen_wxai_grasp_point_in_link6"] == [0.156062, 0.0, 0.0]
    assert "fineart_audited_right_base_in_left_base_m" not in moved_grasp_point


def test_fineart_estimated_placement_ignores_the_audited_right_base_but_not_the_grasp_point(monkeypatch):
    moved = _fineart_signature(monkeypatch, "estimated", (0.915, 0.0, 0.0), (0.156062, 0.0, 0.0))

    assert "fineart_audited_right_base_in_left_base_m" not in moved
    assert moved["trossen_wxai_grasp_point_in_link6"] == [0.156062, 0.0, 0.0]


def test_fineart_hash_changes_with_the_applied_geometry_and_keeps_its_legacy_hash(monkeypatch):
    config = _StubConfig(lerobot_dataset_class="fineart", fineart_arm_placement="audited")

    def config_hash(right_base_in_left_base: tuple, grasp_point_in_link6: tuple) -> str:
        _set_fineart_geometry(monkeypatch, right_base_in_left_base, grasp_point_in_link6)
        return shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)

    legacy_hash = config_hash(_LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, _LEGACY_TROSSEN_GRASP_POINT)

    assert config_hash((0.915, 0.0, 0.0), _LEGACY_TROSSEN_GRASP_POINT) != legacy_hash
    assert config_hash(_LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, (0.156062, 0.0, 0.0)) != legacy_hash
    assert config_hash(_LEGACY_FINEART_RIGHT_BASE_IN_LEFT_BASE, _LEGACY_TROSSEN_GRASP_POINT) == legacy_hash


def _agilex_config(dataset_class: str, repo_id: str) -> _StubConfig:
    return _StubConfig(lerobot_dataset_class=dataset_class, lerobot_datasets=(_StubSpec(repo_id=repo_id),))


def _agilex_signature(monkeypatch, config: _StubConfig, grasp_point_in_link6: tuple) -> dict:
    monkeypatch.setattr(agilex_aloha_kinematics, "GRASP_POINT_IN_LINK6", np.array(grasp_point_in_link6))
    return shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)


def _agilex_hash(monkeypatch, config: _StubConfig, grasp_point_in_link6: tuple) -> str:
    monkeypatch.setattr(agilex_aloha_kinematics, "GRASP_POINT_IN_LINK6", np.array(grasp_point_in_link6))
    return shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)


@pytest.mark.parametrize(
    ("dataset_class", "repo_id"),
    [
        ("robocoin", "RoboCOIN/Cobot_Magic_fold_towel"),
        ("robomind2", "RoboMIND2_AgileX_close_fridge_door"),
        ("robomind2", "RoboMIND2_AgileXMobile_grab_box"),
    ],
)
def test_agilex_loaders_signature_names_the_grasp_point_unless_it_is_the_legacy_one(
    monkeypatch, dataset_class, repo_id
):
    config = _agilex_config(dataset_class, repo_id)

    legacy_signature = _agilex_signature(monkeypatch, config, _LEGACY_AGILEX_GRASP_POINT)
    moved_signature = _agilex_signature(monkeypatch, config, _MOVED_AGILEX_GRASP_POINT)

    assert "agilex_grasp_point_in_link6" not in legacy_signature
    assert moved_signature["agilex_grasp_point_in_link6"] == [0.0, 0.0, 0.13503]
    assert _agilex_hash(monkeypatch, config, _MOVED_AGILEX_GRASP_POINT) != _agilex_hash(
        monkeypatch, config, _LEGACY_AGILEX_GRASP_POINT
    )


@pytest.mark.parametrize(
    ("dataset_class", "repo_id"),
    [
        ("robomind2", "RoboMIND2_Franka_stack_cups"),
        ("fineart", "FineART"),
        ("molmo_yam", "org/repo"),
        ("agibot_beta", "org/repo"),
    ],
)
def test_hash_of_loaders_without_an_agilex_arm_ignores_its_grasp_point(monkeypatch, dataset_class, repo_id):
    config = _agilex_config(dataset_class, repo_id)

    assert "agilex_grasp_point_in_link6" not in _agilex_signature(monkeypatch, config, _MOVED_AGILEX_GRASP_POINT)
    assert _agilex_hash(monkeypatch, config, _MOVED_AGILEX_GRASP_POINT) == _agilex_hash(
        monkeypatch, config, _LEGACY_AGILEX_GRASP_POINT
    )


def test_robomind2_hash_follows_the_agilex_grasp_point_when_any_of_its_datasets_is_not_franka(monkeypatch):
    mixed = _StubConfig(
        lerobot_dataset_class="robomind2",
        lerobot_datasets=(
            _StubSpec(repo_id="RoboMIND2_Franka_stack_cups"),
            _StubSpec(repo_id="RoboMIND2_AgileX_close_fridge_door"),
        ),
    )

    assert _agilex_hash(monkeypatch, mixed, _MOVED_AGILEX_GRASP_POINT) != _agilex_hash(
        monkeypatch, mixed, _LEGACY_AGILEX_GRASP_POINT
    )


def test_hash_changes_with_yam_joint_space_actions_and_omits_them_when_off():
    end_effector_actions = _StubConfig(lerobot_dataset_class="molmo_yam", molmo_yam_apply_forward_kinematics=True)
    joint_actions = dataclasses.replace(end_effector_actions, molmo_yam_joint_space_actions=True)

    signature = shard_eligibility._eligibility_config_signature(end_effector_actions, action_horizon=_ACTION_HORIZON)

    assert "molmo_yam_joint_space_actions" not in signature
    assert shard_eligibility.config_hash(
        end_effector_actions, action_horizon=_ACTION_HORIZON
    ) != shard_eligibility.config_hash(joint_actions, action_horizon=_ACTION_HORIZON)


def test_hash_changes_with_the_yam_rig_spacing_and_omits_the_default():
    default = _StubConfig(lerobot_dataset_class="molmo_yam")
    audited = dataclasses.replace(default, molmo_yam_right_base_spacing_m=0.782)
    other_spacing = dataclasses.replace(default, molmo_yam_right_base_spacing_m=0.8)

    default_signature = shard_eligibility._eligibility_config_signature(default, action_horizon=_ACTION_HORIZON)
    audited_signature = shard_eligibility._eligibility_config_signature(audited, action_horizon=_ACTION_HORIZON)

    assert "molmo_yam_right_base_spacing_m" not in default_signature
    assert audited_signature["molmo_yam_right_base_spacing_m"] == 0.782
    hashes = {
        shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)
        for config in (default, audited, other_spacing)
    }
    assert len(hashes) == 3


_STATE_HISTORY_START_FILTER_LOADERS = ["robomind2", "realsource", "hifi_umi", "hy_embodied"]
_STATE_HISTORY_LAGS = tuple(lag / 10 for lag in range(1, 16))


@pytest.mark.parametrize("dataset_class", _STATE_HISTORY_START_FILTER_LOADERS)
def test_hash_without_state_history_lags_is_unchanged_by_the_lag_fields(dataset_class):
    without_history = _StubConfig(lerobot_dataset_class=dataset_class)
    with_rounding_only = dataclasses.replace(without_history, state_history_lag_rounding="nearest_frame")

    signature = shard_eligibility._eligibility_config_signature(without_history, action_horizon=_ACTION_HORIZON)
    hash_without_history = shard_eligibility.config_hash(without_history, action_horizon=_ACTION_HORIZON)

    assert "state_history_lag_seconds" not in signature
    assert "state_history_lag_rounding" not in signature
    assert shard_eligibility.config_hash(with_rounding_only, action_horizon=_ACTION_HORIZON) == hash_without_history


@pytest.mark.parametrize("dataset_class", _STATE_HISTORY_START_FILTER_LOADERS)
def test_hash_changes_with_the_state_history_lags_and_their_rounding(dataset_class):
    without_history = _StubConfig(lerobot_dataset_class=dataset_class)
    exact = dataclasses.replace(without_history, state_history_lag_seconds=_STATE_HISTORY_LAGS)
    shorter = dataclasses.replace(without_history, state_history_lag_seconds=_STATE_HISTORY_LAGS[:-1])
    snapped = dataclasses.replace(exact, state_history_lag_rounding="nearest_frame")

    exact_signature = shard_eligibility._eligibility_config_signature(exact, action_horizon=_ACTION_HORIZON)
    snapped_signature = shard_eligibility._eligibility_config_signature(snapped, action_horizon=_ACTION_HORIZON)

    assert exact_signature["state_history_lag_seconds"] == list(_STATE_HISTORY_LAGS)
    assert "state_history_lag_rounding" not in exact_signature
    assert snapped_signature["state_history_lag_rounding"] == "nearest_frame"
    hashes = {
        shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)
        for config in (without_history, exact, shorter, snapped)
    }
    assert len(hashes) == 4


@pytest.mark.parametrize("dataset_class", ["robocoin", "fineart", "human_1m", "molmo_yam", "agibot_beta"])
def test_hash_ignores_the_state_history_of_loaders_whose_start_filters_do_not_read_it(dataset_class):
    without_history = _StubConfig(lerobot_dataset_class=dataset_class)
    with_history = dataclasses.replace(
        without_history, state_history_lag_seconds=_STATE_HISTORY_LAGS, state_history_lag_rounding="nearest_frame"
    )

    hash_without_history = shard_eligibility.config_hash(without_history, action_horizon=_ACTION_HORIZON)

    assert shard_eligibility.config_hash(with_history, action_horizon=_ACTION_HORIZON) == hash_without_history


def test_the_hifi_umi_signature_names_its_start_filter_thresholds():
    signature = shard_eligibility._eligibility_config_signature(
        _StubConfig(lerobot_dataset_class="hifi_umi"), action_horizon=_ACTION_HORIZON
    )

    assert signature["hifi_umi_start_filter"] == [
        hifi_umi_lerobot_dataset.RELATIVE_JUMP_M,
        hifi_umi_lerobot_dataset.MIN_LEFT_ON_LEFT_SHARE,
        hifi_umi_lerobot_dataset.HEAD_TRACKING_JUMP_M,
    ]


@pytest.mark.parametrize("dataset_class", ["robomind2", "human_1m"])
def test_the_signatures_of_other_loaders_have_no_hifi_umi_start_filter(dataset_class):
    signature = shard_eligibility._eligibility_config_signature(
        _StubConfig(lerobot_dataset_class=dataset_class), action_horizon=_ACTION_HORIZON
    )

    assert "hifi_umi_start_filter" not in signature


def test_hash_changes_with_a_hifi_umi_start_filter_threshold(monkeypatch):
    config = _StubConfig(lerobot_dataset_class="hifi_umi")
    hash_before = shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)

    monkeypatch.setattr(hifi_umi_lerobot_dataset, "RELATIVE_JUMP_M", hifi_umi_lerobot_dataset.RELATIVE_JUMP_M + 0.01)

    assert shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON) != hash_before


@pytest.mark.parametrize(
    "dataset_class",
    ["robomind2", "realsource", "fineart", "hifi_umi", "human_1m", "hy_embodied"],
)
def test_hash_changes_with_the_image_view_span_of_loaders_that_filter_starts_by_it(dataset_class):
    def config_hash(offsets: tuple[float, ...]) -> str:
        config = _StubConfig(lerobot_dataset_class=dataset_class, image_views=(_StubImageView(offsets),))
        return shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)

    assert config_hash((-1.5, 0.0, 3.0)) != config_hash((0.0, 3.0))
    assert config_hash((-1.5, 0.0, 3.0)) != config_hash((-1.5, 0.0, 2.0))
    assert config_hash((-1.5, 0.0, 3.0)) == config_hash((-1.5, 1.0, 3.0))


def test_hash_ignores_image_views_of_loaders_that_do_not_filter_starts_by_them():
    without_views = _StubConfig(lerobot_dataset_class="robocoin")
    with_views = dataclasses.replace(without_views, image_views=(_StubImageView((-1.5, 0.0, 3.0)),))
    assert shard_eligibility.config_hash(with_views, action_horizon=_ACTION_HORIZON) == shard_eligibility.config_hash(
        without_views, action_horizon=_ACTION_HORIZON
    )


def test_hash_changes_with_action_horizon():
    config = _StubConfig()
    assert shard_eligibility.config_hash(config, action_horizon=4) != shard_eligibility.config_hash(
        config, action_horizon=8
    )


@pytest.mark.parametrize("action_horizon", [0, -1, 4.0, True, "4"])
def test_hash_rejects_non_positive_int_action_horizon(action_horizon):
    with pytest.raises(ValueError, match="action_horizon must be a positive int"):
        shard_eligibility.config_hash(_StubConfig(), action_horizon=action_horizon)


def _signature(**fields):
    return shard_eligibility._eligibility_config_signature(_StubConfig(**fields), action_horizon=_ACTION_HORIZON)


def _digest(**fields):
    return shard_eligibility.config_hash(_StubConfig(**fields), action_horizon=_ACTION_HORIZON)


_PLAIN_MOLMO_YAM = {"lerobot_dataset_class": "molmo_yam", "molmo_yam_apply_forward_kinematics": True}
_ABC_LOADER = {**_PLAIN_MOLMO_YAM, "abc_subtask_prompts": True}
_EE_POSE_CALIBRATED_MOLMO_YAM = {**_PLAIN_MOLMO_YAM, "molmo_yam_calibrate_mount_from_ee_pose": True}


def test_a_non_default_yam_rig_calibration_changes_the_signature_only_when_joints_are_projected():
    loader_fields = _PLAIN_MOLMO_YAM
    without_projection = {**loader_fields, "molmo_yam_apply_forward_kinematics": False}

    assert "yam_eef_calibration" not in _signature(**without_projection)
    assert "yam_eef_calibration" in _signature(**loader_fields)
    assert _digest(**loader_fields) != _digest(**without_projection)


def test_the_molmo_yam_signature_records_the_arm_spacing_and_grasp_point():
    recorded = _signature(**_PLAIN_MOLMO_YAM)["yam_eef_calibration"]
    calibration = yam_kinematics.MOLMO_YAM_EEF_CALIBRATION
    assert recorded["right_base_position"] == calibration.right_base_position.tolist()
    assert recorded["grasp_point_in_flange"] == calibration.grasp_point_in_flange.tolist()


def test_yam_signatures_follow_the_calibration_values_of_their_loader(monkeypatch):
    original_digest = _digest(**_PLAIN_MOLMO_YAM)
    shifted_grasp_point = yam_kinematics.MOLMO_YAM_EEF_CALIBRATION.grasp_point_in_flange + np.array([0.0, 0.0, 0.01])
    monkeypatch.setattr(
        yam_kinematics,
        "MOLMO_YAM_EEF_CALIBRATION",
        dataclasses.replace(yam_kinematics.MOLMO_YAM_EEF_CALIBRATION, grasp_point_in_flange=shifted_grasp_point),
    )
    assert _digest(**_PLAIN_MOLMO_YAM) != original_digest

    monkeypatch.setattr(yam_kinematics, "MOLMO_YAM_EEF_CALIBRATION", yam_kinematics.DEFAULT_EEF_CALIBRATION)
    assert "yam_eef_calibration" not in _signature(**_PLAIN_MOLMO_YAM)
    assert _digest(**_PLAIN_MOLMO_YAM) == _digest(**{**_PLAIN_MOLMO_YAM, "molmo_yam_apply_forward_kinematics": False})


def test_the_molmo_yam_signature_follows_the_right_base_of_its_default_rig(monkeypatch):
    original_digest = _digest(**_PLAIN_MOLMO_YAM)
    moved_rig = dataclasses.replace(
        yam_kinematics.MOLMO_YAM_EEF_CALIBRATION, right_base_position=np.array([0.0, -0.505, 0.0])
    )
    monkeypatch.setattr(yam_kinematics, "MOLMO_YAM_EEF_CALIBRATION", moved_rig)

    assert _digest(**_PLAIN_MOLMO_YAM) != original_digest
    assert _signature(**_PLAIN_MOLMO_YAM)["yam_eef_calibration"]["right_base_position"] == [0.0, -0.505, 0.0]


@pytest.mark.parametrize(
    "loader_fields",
    [
        _ABC_LOADER,
        _EE_POSE_CALIBRATED_MOLMO_YAM,
        {"lerobot_dataset_class": "robocoin", "molmo_yam_apply_forward_kinematics": True},
        {"lerobot_dataset_class": "agibot_world", "molmo_yam_apply_forward_kinematics": True},
        {"lerobot_dataset_class": None, "molmo_yam_apply_forward_kinematics": True},
    ],
    ids=["abc", "ee_pose_calibrated_molmo_yam", "robocoin", "agibot_world", "no_loader"],
)
def test_signatures_of_loaders_without_a_non_default_fixed_rig_calibration_are_unchanged(loader_fields):
    without_projection = {**loader_fields, "molmo_yam_apply_forward_kinematics": False}

    assert "yam_eef_calibration" not in _signature(**loader_fields)
    assert _signature(**loader_fields) == _signature(**without_projection)
    assert _digest(**loader_fields) == _digest(**without_projection)


def test_signature_calibration_follows_the_loader_class_default():
    from optimist_data.abc_lerobot_dataset import AbcLeRobotDataset
    from optimist_data.molmo_yam_lerobot_dataset import MolmoYamLeRobotDataset

    def values(calibration):
        return calibration.right_base_position.tolist(), calibration.grasp_point_in_flange.tolist()

    for loader_fields, loader_class in (
        (_PLAIN_MOLMO_YAM, MolmoYamLeRobotDataset),
        (_ABC_LOADER, AbcLeRobotDataset),
    ):
        resolved = shard_eligibility._fixed_yam_rig_calibration(_StubConfig(**loader_fields))
        assert resolved is not None
        assert values(resolved) == values(loader_class._default_eef_calibration)


def _rig_table_fields(table_path, statuses=("VERIFIED_CAMERA",), loader_fields=None) -> dict:
    return {
        **(_PLAIN_MOLMO_YAM if loader_fields is None else loader_fields),
        "molmo_yam_episode_calibration_table_path": str(table_path),
        "molmo_yam_episode_calibration_table_statuses": statuses,
    }


def test_a_rig_table_binds_its_content_and_its_admitted_statuses_to_the_signature(tmp_path):
    # Every content gets its own path: a table's hash is read once per path.
    table = tmp_path / "rows_a.parquet"
    table.write_bytes(b"rows a")
    changed_table = tmp_path / "rows_b.parquet"
    changed_table.write_bytes(b"rows b")
    moved_table = tmp_path / "moved" / "rows_a.parquet"
    moved_table.parent.mkdir()
    moved_table.write_bytes(b"rows a")
    digest = _digest(**_rig_table_fields(table))

    assert _signature(**_rig_table_fields(table))["molmo_yam_episode_calibration_table"] == {
        "sha256": hashlib.sha256(b"rows a").hexdigest(),
        "statuses": ["VERIFIED_CAMERA"],
    }
    assert _digest(**_rig_table_fields(changed_table)) != digest
    assert _digest(**_rig_table_fields(table, ("VERIFIED_CAMERA", "VERIFIED_LOGGED_POSE"))) != digest
    assert _digest(**_rig_table_fields(moved_table)) == digest
    assert _digest(**_rig_table_fields(table, ("VERIFIED_LOGGED_POSE", "VERIFIED_CAMERA"))) == _digest(
        **_rig_table_fields(table, ("VERIFIED_CAMERA", "VERIFIED_LOGGED_POSE"))
    )


@pytest.mark.parametrize("loader_fields", [_PLAIN_MOLMO_YAM, _ABC_LOADER], ids=["molmo_yam", "abc"])
def test_a_rig_table_replaces_the_loaders_fixed_rig_calibration_in_the_signature(tmp_path, loader_fields):
    table = tmp_path / "rows.parquet"
    table.write_bytes(b"rows")
    fields = _rig_table_fields(table, loader_fields=loader_fields)

    assert shard_eligibility._fixed_yam_rig_calibration(_StubConfig(**fields)) is None
    assert "yam_eef_calibration" not in _signature(**fields)


@pytest.mark.parametrize(
    "loader_fields",
    [{}, _PLAIN_MOLMO_YAM, _ABC_LOADER, _EE_POSE_CALIBRATED_MOLMO_YAM],
    ids=["no_loader_fields", "molmo_yam", "abc", "ee_pose_calibrated_molmo_yam"],
)
def test_signatures_without_a_rig_table_have_no_rig_table_key(loader_fields):
    assert "molmo_yam_episode_calibration_table" not in _signature(**loader_fields)


def test_write_then_eligible_episodes_round_trip(tmp_path):
    config = _StubConfig(skip_subtask_instructions=("x",))
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    episode_ranges = _episode_ranges(3)
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo_a",
        # Writers accept both tuples and int64 arrays of starts.
        {0: np.array([0, 5], dtype=np.int64), 1: (), 2: (20, 23)},
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
    )
    assert shard_eligibility.eligible_episodes(
        config,
        (0,),
        "org/repo_a",
        episode_ranges,
        action_horizon=_ACTION_HORIZON,
        source_fingerprint=_SOURCE_FINGERPRINT,
        prefix=str(tmp_path),
    ) == frozenset({0, 2})


def test_missing_sidecar_hard_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="compute_shard_eligibility"):
        shard_eligibility.eligible_episodes(
            _StubConfig(),
            (0,),
            "org/absent",
            (),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_different_config_does_not_read_another_configs_sidecar(tmp_path):
    written = _StubConfig(max_episode_length_seconds=120.0)
    shard_eligibility.write_sidecar(
        shard_eligibility.sidecar_root(written, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path)),
        (0,),
        "org/repo",
        {0: (0,)},
        _episode_ranges(1),
        source_fingerprint=_SOURCE_FINGERPRINT,
    )
    changed = _StubConfig(max_episode_length_seconds=60.0)
    with pytest.raises(FileNotFoundError):
        shard_eligibility.eligible_episodes(
            changed,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_sidecar_stores_compact_offsets_and_reader_returns_uint64_views(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    starts = {episode: (100, 105) if episode == 10 else () for episode in range(12)}
    episode_ranges = _episode_ranges(12)
    shard_eligibility.write_sidecar(
        root, (0,), "org/repo", starts, episode_ranges, source_fingerprint=_SOURCE_FINGERPRINT
    )
    payload, blob_path = _metadata_and_blob(root)
    assert payload["source_id"] == [0]
    assert len(payload["episode_boundaries_sha256"]) == 64
    assert payload["episode_offsets"] == [0] * 11 + [2, 2]
    assert payload["blob_byte_count"] == 16
    assert blob_path.read_bytes() == struct.pack("<QQ", 100, 105)
    eligible = shard_eligibility.eligible_episodes(
        config,
        (0,),
        "org/repo",
        episode_ranges,
        action_horizon=_ACTION_HORIZON,
        source_fingerprint=_SOURCE_FINGERPRINT,
        prefix=str(tmp_path),
    )
    assert eligible == frozenset({10})
    assert all(isinstance(episode, int) for episode in eligible)
    read_starts = shard_eligibility.read_sampleable_frame_indices(
        config,
        (0,),
        "org/repo",
        episode_ranges,
        action_horizon=_ACTION_HORIZON,
        source_fingerprint=_SOURCE_FINGERPRINT,
        prefix=str(tmp_path),
    )
    assert read_starts[10].dtype == np.dtype("<u8")
    assert read_starts[10].flags.writeable is False
    np.testing.assert_array_equal(read_starts[10], np.array([100, 105], dtype=np.uint64))
    assert read_starts[10].base is read_starts[11].base


@pytest.mark.parametrize(
    ("payload_update", "error_pattern"),
    [
        ({"episode_offsets": [0.0, 1]}, "invalid episode offsets"),
        ({"episode_offsets": [False, 1]}, "invalid episode offsets"),
        ({"episode_offsets": [0, 2, 1]}, "invalid episode offsets"),
        ({"episode_offsets": [0]}, "invalid episode offsets"),
        ({"total_episodes": True}, "invalid total_episodes"),
        ({"blob_byte_count": True}, "invalid blob byte count"),
    ],
)
def test_reader_rejects_noncanonical_metadata_fields(tmp_path, payload_update, error_pattern):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root, (0,), "org/repo", {0: (1,)}, _episode_ranges(1), source_fingerprint=_SOURCE_FINGERPRINT
    )
    path = next(root.glob("*.json"))
    payload = json.loads(path.read_text())
    payload.update(payload_update)
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=error_pattern):
        shard_eligibility.eligible_episodes(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


@pytest.mark.parametrize(
    ("starts", "error_pattern"),
    [
        ({-1: (1,)}, "non-negative"),
        ({0: (-1,)}, "non-negative"),
        ({0: (2, 1)}, "sorted and unique"),
        ({0: (1, 1)}, "sorted and unique"),
    ],
)
def test_write_rejects_invalid_starts(tmp_path, starts, error_pattern):
    with pytest.raises(ValueError, match=error_pattern):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            (0,),
            "org/repo",
            starts,
            _episode_ranges(1),
            source_fingerprint=_SOURCE_FINGERPRINT,
        )


def test_write_rejects_incomplete_episode_index_range(tmp_path):
    with pytest.raises(ValueError, match="every positional episode index"):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            (0,),
            "org/repo",
            {1: (1,)},
            _episode_ranges(1),
            source_fingerprint=_SOURCE_FINGERPRINT,
        )


def test_write_rejects_frame_outside_its_episode(tmp_path):
    with pytest.raises(ValueError, match="fall outside"):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            (0,),
            "org/repo",
            {0: (10,)},
            _episode_ranges(1),
            source_fingerprint=_SOURCE_FINGERPRINT,
        )


@pytest.mark.parametrize("source_id", [(), [0], (-1,), (True,), (0, "1")])
def test_write_rejects_invalid_source_id(tmp_path, source_id):
    with pytest.raises(ValueError, match="Dataset source ID"):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            source_id,
            "org/repo",
            {0: (1,)},
            _episode_ranges(1),
            source_fingerprint=_SOURCE_FINGERPRINT,
        )
    assert list(epath.Path(tmp_path).iterdir()) == []


def test_repeated_repository_occurrences_have_distinct_sidecars(tmp_path):
    config = _StubConfig(
        lerobot_datasets=(
            _StubSpec(keep_episode_indices=(0,)),
            _StubSpec(keep_episode_indices=(1,)),
        )
    )
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    episode_ranges = _episode_ranges(2)
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo",
        {0: (1,), 1: ()},
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
    )
    shard_eligibility.write_sidecar(
        root,
        (1,),
        "org/repo",
        {0: (), 1: (11,)},
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
    )

    assert len(list(root.glob("*.json"))) == 2
    _assert_starts(
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            episode_ranges,
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        ),
        {0: (1,), 1: ()},
    )
    _assert_starts(
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (1,),
            "org/repo",
            episode_ranges,
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        ),
        {0: (), 1: (11,)},
    )


def test_writer_canonicalizes_out_of_order_episode_mapping(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    episode_ranges = _episode_ranges(2)
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo",
        {1: (11,), 0: (1,)},
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
    )

    _assert_starts(
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            episode_ranges,
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        ),
        {0: (1,), 1: (11,)},
    )


def test_reader_rejects_changed_episode_boundaries(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo",
        {0: (1,)},
        ((0, 10),),
        source_fingerprint=_SOURCE_FINGERPRINT,
    )

    with pytest.raises(ValueError, match="does not match the current episode boundaries"):
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            ((0, 11),),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_reader_rejects_changed_source_fingerprint(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo",
        {0: (1,)},
        _episode_ranges(1),
        source_fingerprint=_SOURCE_FINGERPRINT,
    )

    with pytest.raises(ValueError, match="has source fingerprint"):
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint="b" * 64,
            prefix=str(tmp_path),
        )


@pytest.mark.parametrize("source_fingerprint", ["a" * 63, "A" * 64, True])
def test_write_rejects_noncanonical_source_fingerprint(tmp_path, source_fingerprint):
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            (0,),
            "org/repo",
            {0: (1,)},
            _episode_ranges(1),
            source_fingerprint=source_fingerprint,
        )


def test_reader_rejects_truncated_blob(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo",
        {0: (1, 2)},
        _episode_ranges(1),
        source_fingerprint=_SOURCE_FINGERPRINT,
    )
    _, blob_path = _metadata_and_blob(root)
    blob_path.write_bytes(blob_path.read_bytes()[:-1])

    with pytest.raises(ValueError, match="has 15 bytes, expected 16"):
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_reader_rejects_blob_hash_mismatch(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root,
        (0,),
        "org/repo",
        {0: (1, 2)},
        _episode_ranges(1),
        source_fingerprint=_SOURCE_FINGERPRINT,
    )
    _, blob_path = _metadata_and_blob(root)
    blob_contents = bytearray(blob_path.read_bytes())
    blob_contents[0] ^= 1
    blob_path.write_bytes(bytes(blob_contents))

    with pytest.raises(ValueError, match="failed its SHA-256 check"):
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_atomic_write_cleans_temporary_file_after_publish_failure(tmp_path):
    target = epath.Path(tmp_path) / "existing-directory"
    target.mkdir()

    with pytest.raises(OSError, match=r"[Dd]irectory"):
        shard_eligibility._atomic_write(target, b"content")

    assert list(epath.Path(tmp_path).glob(".*.partial")) == []


def test_content_addressed_blob_publish_accepts_identical_concurrent_winner(monkeypatch, tmp_path):
    contents = b"shared eligibility starts"
    local_path = tmp_path / "optimist-eligibility-random.u64le"
    local_path.write_bytes(contents)
    destination = epath.Path(tmp_path / "remote" / f"starts-{hashlib.sha256(contents).hexdigest()}.u64le")
    path_type = type(destination)

    def lose_publish_race(temporary_path, target):
        target.write_bytes(contents)
        temporary_path.unlink()
        raise FileNotFoundError("concurrent publisher already moved equivalent content")

    monkeypatch.setattr(path_type, "replace", lose_publish_race)

    shard_eligibility._publish_file(local_path, destination)

    assert destination.read_bytes() == contents
    assert list(destination.parent.glob(".*.partial")) == []


def test_content_addressed_blob_publish_rejects_conflicting_destination(tmp_path):
    contents = b"expected eligibility starts"
    local_path = tmp_path / f"starts-{hashlib.sha256(contents).hexdigest()}.u64le"
    local_path.write_bytes(contents)
    destination = epath.Path(tmp_path / "remote" / local_path.name)
    destination.parent.mkdir()
    destination.write_bytes(b"corrupt")

    with pytest.raises(FileExistsError, match="unexpected contents"):
        shard_eligibility._publish_file(local_path, destination)


def test_zero_byte_gcs_blob_accepts_existing_empty_object(monkeypatch, tmp_path):
    local_path = tmp_path / f"starts-{hashlib.sha256(b'').hexdigest()}.u64le"
    local_path.write_bytes(b"")

    class FakeBlob:
        size = None

        def upload_from_string(self, contents, *, if_generation_match):
            raise shard_eligibility.google_exceptions.PreconditionFailed("already exists")

        def reload(self):
            self.size = 0

    class FakeBucket:
        def blob(self, name):
            return FakeBlob()

    class FakeClient:
        def bucket(self, name):
            return FakeBucket()

    monkeypatch.setattr(shard_eligibility.storage, "Client", FakeClient)

    shard_eligibility._publish_file(local_path, epath.Path(f"gs://test-bucket/eligibility/{local_path.name}"))


def test_writer_does_not_publish_metadata_after_blob_failure(monkeypatch, tmp_path):
    writes = []

    def fail_blob_write(local_path, destination):
        writes.append(destination)
        raise OSError("blob publication failed")

    monkeypatch.setattr(shard_eligibility, "_publish_file", fail_blob_write)

    with pytest.raises(OSError, match="blob publication failed"):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            (0,),
            "org/repo",
            {0: (1,)},
            _episode_ranges(1),
            source_fingerprint=_SOURCE_FINGERPRINT,
        )

    # Metadata must never reference a blob that was not published.
    assert len(writes) == 1
    assert writes[0].name.endswith(".u64le")
    assert list(epath.Path(tmp_path).glob("*.json")) == []


def test_writer_cleans_temporary_blob_after_streaming_failure(monkeypatch, tmp_path):
    named_temporary_file = shard_eligibility.tempfile.NamedTemporaryFile

    class FailingTemporaryBlob:
        def __init__(self, **kwargs):
            self._file = named_temporary_file(dir=tmp_path, **kwargs)
            self.name = self._file.name

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self._file.close()

        def write(self, contents):
            self._file.write(memoryview(contents)[:1])
            raise OSError("blob streaming failed")

    def create_temporary_blob(**kwargs):
        return FailingTemporaryBlob(**kwargs)

    monkeypatch.setattr(shard_eligibility.tempfile, "NamedTemporaryFile", create_temporary_blob)

    with pytest.raises(OSError, match="blob streaming failed"):
        shard_eligibility.write_sidecar(
            epath.Path(tmp_path),
            (0,),
            "org/repo",
            {0: (1,)},
            _episode_ranges(1),
            source_fingerprint=_SOURCE_FINGERPRINT,
        )

    assert list(epath.Path(tmp_path).glob("optimist-eligibility-*.u64le")) == []


@pytest.mark.parametrize("tampered_source_id", [[1], [0.0], [False]])
def test_reader_rejects_tampered_or_noncanonical_source_identity(tmp_path, tampered_source_id):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root, (0,), "org/repo", {0: (1,)}, _episode_ranges(1), source_fingerprint=_SOURCE_FINGERPRINT
    )
    path = next(root.glob("*.json"))
    payload = json.loads(path.read_text())
    payload["source_id"] = tampered_source_id
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="is for source"):
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_hash_qualified_filename_distinguishes_colliding_safe_repo_ids(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root, (0,), "a/b", {0: (0,)}, _episode_ranges(1), source_fingerprint=_SOURCE_FINGERPRINT
    )
    shard_eligibility.write_sidecar(
        root, (0,), "a__b", {0: ()}, _episode_ranges(1), source_fingerprint=_SOURCE_FINGERPRINT
    )
    assert len(list(root.glob("*.json"))) == 2
    assert shard_eligibility.eligible_episodes(
        config,
        (0,),
        "a/b",
        _episode_ranges(1),
        action_horizon=_ACTION_HORIZON,
        source_fingerprint=_SOURCE_FINGERPRINT,
        prefix=str(tmp_path),
    ) == frozenset({0})
    assert (
        shard_eligibility.eligible_episodes(
            config,
            (0,),
            "a__b",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )
        == frozenset()
    )


def test_current_signature_does_not_reuse_version_four_sidecars(tmp_path):
    config = _StubConfig()
    legacy_signature = shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)
    legacy_signature["version"] = 4
    legacy_hash = hashlib.sha256(json.dumps(legacy_signature, sort_keys=True).encode()).hexdigest()[:16]
    legacy_root = epath.Path(tmp_path) / legacy_hash
    shard_eligibility.write_sidecar(
        legacy_root,
        (0,),
        "org/repo",
        {0: (1,)},
        _episode_ranges(1),
        source_fingerprint=_SOURCE_FINGERPRINT,
    )

    with pytest.raises(FileNotFoundError, match="compute_shard_eligibility"):
        shard_eligibility.eligible_episodes(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


@pytest.mark.parametrize("version", [4, 5.0, True])
def test_reader_rejects_noncurrent_or_noncanonical_schema_version(tmp_path, version):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    shard_eligibility.write_sidecar(
        root, (0,), "org/repo", {0: (1,)}, _episode_ranges(1), source_fingerprint=_SOURCE_FINGERPRINT
    )
    path = next(root.glob("*.json"))
    payload = json.loads(path.read_text())
    payload["version"] = version
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="Recompute"):
        shard_eligibility.read_sampleable_frame_indices(
            config,
            (0,),
            "org/repo",
            _episode_ranges(1),
            action_horizon=_ACTION_HORIZON,
            source_fingerprint=_SOURCE_FINGERPRINT,
            prefix=str(tmp_path),
        )


def test_episode_shard_positions_interleave_owned_episodes():
    assert shard_eligibility.episode_shard_positions((4, 0, 2, 9, 7), episode_shard_index=0, num_episode_shards=2) == (
        0,
        4,
        9,
    )
    assert shard_eligibility.episode_shard_positions((4, 0, 2, 9, 7), episode_shard_index=1, num_episode_shards=2) == (
        2,
        7,
    )


def test_partial_sidecars_merge_into_the_full_start_mapping(tmp_path):
    config = _StubConfig()
    root = shard_eligibility.sidecar_root(config, action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    episode_ranges = _episode_ranges(4)
    shard_eligibility.write_partial_sidecar(
        root,
        (0,),
        "org/repo_a",
        {0: (0, 5), 2: ()},
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
        episode_shard_index=0,
        num_episode_shards=2,
    )
    with pytest.raises(FileNotFoundError, match="Missing partial"):
        shard_eligibility.merge_partial_sidecars(
            root,
            (0,),
            "org/repo_a",
            episode_ranges,
            source_fingerprint=_SOURCE_FINGERPRINT,
            num_episode_shards=2,
            owned_positions=None,
        )
    shard_eligibility.write_partial_sidecar(
        root,
        (0,),
        "org/repo_a",
        {1: (12,), 3: (30, 31)},
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
        episode_shard_index=1,
        num_episode_shards=2,
    )
    merged = shard_eligibility.merge_partial_sidecars(
        root,
        (0,),
        "org/repo_a",
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
        num_episode_shards=2,
        owned_positions=None,
    )
    assert {position: starts.tolist() for position, starts in merged.items()} == {
        0: [0, 5],
        1: [12],
        2: [],
        3: [30, 31],
    }
    with pytest.raises(ValueError, match="another source fingerprint"):
        shard_eligibility.merge_partial_sidecars(
            root,
            (0,),
            "org/repo_a",
            episode_ranges,
            source_fingerprint="b" * 64,
            num_episode_shards=2,
            owned_positions=None,
        )


def test_merge_rejects_episodes_no_shard_reported(tmp_path):
    root = shard_eligibility.sidecar_root(_StubConfig(), action_horizon=_ACTION_HORIZON, prefix=str(tmp_path))
    episode_ranges = _episode_ranges(3)
    for episode_shard_index, starts in enumerate(({0: (1,)}, {1: ()})):
        shard_eligibility.write_partial_sidecar(
            root,
            (0,),
            "org/repo_a",
            starts,
            episode_ranges,
            source_fingerprint=_SOURCE_FINGERPRINT,
            episode_shard_index=episode_shard_index,
            num_episode_shards=2,
        )
    with pytest.raises(ValueError, match=r"No episode shard reported episodes \[2\]"):
        shard_eligibility.merge_partial_sidecars(
            root,
            (0,),
            "org/repo_a",
            episode_ranges,
            source_fingerprint=_SOURCE_FINGERPRINT,
            num_episode_shards=2,
            owned_positions=None,
        )
    merged = shard_eligibility.merge_partial_sidecars(
        root,
        (0,),
        "org/repo_a",
        episode_ranges,
        source_fingerprint=_SOURCE_FINGERPRINT,
        num_episode_shards=2,
        owned_positions=(0, 1),
    )
    assert {position: starts.tolist() for position, starts in merged.items()} == {0: [1], 1: [], 2: []}
    with pytest.raises(ValueError, match=r"outside the spec's episodes"):
        shard_eligibility.merge_partial_sidecars(
            root,
            (0,),
            "org/repo_a",
            episode_ranges,
            source_fingerprint=_SOURCE_FINGERPRINT,
            num_episode_shards=2,
            owned_positions=(0,),
        )


def _placement_config(tmp_path, table_name: str = "placement.parquet", **placement_fields) -> _StubConfig:
    table = tmp_path / table_name
    table.write_bytes(table_name.encode())
    placement = robocoin_lerobot_dataset.RightBasePlacement(table_path=str(table), **placement_fields)
    return _StubConfig(lerobot_dataset_class="robocoin", robocoin_right_base_placement=placement)


def test_robocoins_right_base_placement_binds_its_table_content_and_parameters_to_the_signature(tmp_path):
    placed = _placement_config(tmp_path)
    unplaced = _StubConfig(lerobot_dataset_class="robocoin")

    signature = shard_eligibility._eligibility_config_signature(placed, action_horizon=_ACTION_HORIZON)

    assert signature["robocoin_right_base_placement"] == {
        "sha256": hashlib.sha256(b"placement.parquet").hexdigest(),
        "robot_type": "Cobot_Magic",
        "sdk_cohort": "A",
        "right_base_spacing_m": 0.64,
    }
    assert "robocoin_right_base_placement" not in shard_eligibility._eligibility_config_signature(
        unplaced, action_horizon=_ACTION_HORIZON
    )
    variants = [
        _placement_config(tmp_path, right_base_spacing_m=0.65),
        _placement_config(tmp_path, sdk_cohort="B"),
        _placement_config(tmp_path, robot_type="Split_aloha"),
        _placement_config(tmp_path, table_name="changed.parquet"),
    ]
    hashes = {
        shard_eligibility.config_hash(config, action_horizon=_ACTION_HORIZON)
        for config in (unplaced, placed, *variants)
    }
    assert len(hashes) == 6


def test_beta_signature_names_its_built_in_gripper_delay_unless_its_specs_set_their_own():
    def signature(spec: _StubSpec) -> dict:
        config = _StubConfig(lerobot_dataset_class="agibot_beta", lerobot_datasets=(spec,))
        return shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)

    built_in = signature(_StubSpec())
    own_delay = signature(_StubSpec(commanded_action_delay_s=0.9))
    no_delay = signature(_StubSpec(commanded_action_delay_s=0.0))

    delay_key = "agibot_beta_commanded_gripper_delay_seconds"
    assert built_in[delay_key] == agibot_beta_lerobot_dataset.COMMANDED_GRIPPER_DELAY_SECONDS
    assert "commanded_action_delay_s" not in built_in["datasets"][0]
    assert delay_key not in own_delay
    assert own_delay["datasets"][0]["commanded_action_delay_s"] == 0.9
    assert delay_key not in no_delay
    assert "commanded_action_delay_s" not in no_delay["datasets"][0]
    assert len({json.dumps(signature_, sort_keys=True) for signature_ in (built_in, own_delay, no_delay)}) == 3


def test_beta_signature_tells_a_spec_on_the_built_in_delay_from_one_without_a_delay_beside_specs_with_their_own():
    def signature(*delays: float | None) -> dict:
        specs = tuple(
            _StubSpec(repo_id=f"org/repo{index}", commanded_action_delay_s=delay) for index, delay in enumerate(delays)
        )
        config = _StubConfig(lerobot_dataset_class="agibot_beta", lerobot_datasets=specs)
        return shard_eligibility._eligibility_config_signature(config, action_horizon=_ACTION_HORIZON)

    built_in_beside_own = signature(None, 0.2)
    none_beside_own = signature(0.0, 0.2)

    built_in_key = "built_in_commanded_action_delay_s"
    assert (
        built_in_beside_own["datasets"][0][built_in_key] == agibot_beta_lerobot_dataset.COMMANDED_GRIPPER_DELAY_SECONDS
    )
    assert built_in_key not in built_in_beside_own["datasets"][1]
    assert not any(built_in_key in entry for entry in none_beside_own["datasets"])
    assert json.dumps(built_in_beside_own, sort_keys=True) != json.dumps(none_beside_own, sort_keys=True)
    for uniform in (signature(None, None), signature(0.0, 0.2), signature(0.0, 0.0)):
        assert not any(built_in_key in entry for entry in uniform["datasets"])
