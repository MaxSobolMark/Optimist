"""Synthetic tests for the dataset-alignment app.

These exercise the matcher math and the 3D geometry without constructing any
dataset.
"""

import dataclasses
import sys
import types
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.unified_state_action_spaces as _sas
from optimist_data.xarm_real_lerobot_dataset import XarmRealLeRobotDataset

from . import app as _app
from . import axis_isolation as _axis
from . import data_access as _da
from . import mapping_builder as _mb
from . import matching as _matching
from . import timeseries as _timeseries
from . import viz3d as _viz3d


def test_cli_help_renders(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["app", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        _app.main()
    assert exit_info.value.code == 0
    assert "--abc-ee-pose-only" in capsys.readouterr().out


def test_launch_is_local_and_reuses_clips_only_when_requested(monkeypatch, tmp_path):
    argv = [
        "app",
        "--agibot-root",
        "a",
        "--robocoin-root",
        "b",
        "--session-root",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(_da, "DatasetAccessor", mock.Mock())
    build = mock.Mock()
    monkeypatch.setattr(_app, "build_app", build)
    _app.main()
    launch = build.return_value.queue.return_value.launch
    assert launch.call_args.kwargs["server_name"] == "127.0.0.1"
    cache = build.call_args.kwargs["clips_dir"]
    assert cache.is_relative_to(tmp_path.resolve())
    assert cache.stat().st_mode & 0o077 == 0
    (cache / "old.mp4").touch()
    _app.main()
    assert not (build.call_args.kwargs["clips_dir"] / "old.mp4").exists()
    argv.extend(["--clip-cache-dir", str(cache), "--listen-host", "localhost"])
    _app.main()
    assert build.call_args.kwargs["clips_dir"] == cache
    assert launch.call_args.kwargs["server_name"] == "localhost"


class _ConstantStateAccessor:
    """Exercise motion selection on an already mapped state trajectory."""

    ds_kind = "yam"

    def __init__(self, unified: np.ndarray) -> None:
        self._unified = unified

    def unified_state(self, ep: object) -> np.ndarray:
        return self._unified


def test_matching_filters_by_mean_position_range_in_metres():
    # Only the left x axis moves. The gripper spans its entire range in both windows.
    state = np.zeros((20, 16), dtype=np.float32)
    state[:10, 0] = np.linspace(0, 0.03, 10)
    state[10:, 0] = np.linspace(0, 0.09, 10)
    state[:, 14] = np.tile(np.linspace(0, 1, 10), 2)
    episode = _da.EpisodeRef(ds_idx=0, episode_idx=0, repo_name="yam", fps=10, ep_start=0, ep_end=20)
    accessor = _ConstantStateAccessor(state)
    reference = _ConstantStateAccessor(state[:10])

    pairs = _matching.match(accessor, [episode], accessor, [episode], snippet_seconds=1.0)
    assert len(pairs) == 1
    assert pairs[0].a.start == 10
    assert not _matching.match(accessor, [episode], reference, [episode], snippet_seconds=1.0)
    pairs = _matching.match(accessor, [episode], reference, [episode], snippet_seconds=1.0, min_motion=0.004)
    assert pairs[0].a.start == 0


def test_isolation_flags_small_translations_and_rotations_in_their_own_units():
    state = np.zeros((20, 16), dtype=np.float32)
    state[:, 0] = np.linspace(0, 0.015, 20)
    state[:, 3] = np.linspace(0, 0.005, 20)
    state[:, 6:10] = Rotation.from_euler("x", np.linspace(0, 0.15, 20)[:, None]).as_quat()
    state[:, 10:14] = Rotation.from_euler("x", np.linspace(0, 0.35, 20)[:, None]).as_quat()
    episode = _da.EpisodeRef(ds_idx=0, episode_idx=0, repo_name="yam", fps=20, ep_start=0, ep_end=20)
    windows = _axis.isolate_axes(
        _ConstantStateAccessor(state), [episode], window_seconds=1.0, stride_seconds=1.0, rotation_window_seconds=1.0
    )
    assert "near-static" not in windows["left_pos_x"][0].detail
    assert "near-static" in windows["right_pos_x"][0].detail
    assert "near-static" in windows["left_rot_x"][0].detail
    assert "near-static" not in windows["right_rot_x"][0].detail


def test_action_plot_displays_raw_rotation_columns_and_absolute_gripper_values():
    first = np.arange(60, dtype=np.float32).reshape(3, 20)
    second = first + 0.25
    fig = _timeseries.build_action_figure(first, second, fps_a=10, fps_b=20, label_a="A", label_b="B")
    labels = [annotation.text for annotation in fig.layout.annotations]
    assert labels[6:9] == ["L rot col 1 x", "L rot col 1 y", "L rot col 1 z"]
    assert labels[15:] == ["R rot col 2 x", "R rot col 2 y", "R rot col 2 z", "L grip", "R grip"]
    for index in range(20):
        np.testing.assert_array_equal(fig.data[index * 2].y, first[:, index])
        np.testing.assert_array_equal(fig.data[index * 2 + 1].y, second[:, index])


@pytest.mark.parametrize(
    ("dataset", "scalar_first", "label"),
    [("yam", False, "L quat x"), ("yam", True, "L quat w"), ("agibot", False, "R pos x")],
)
def test_native_plot_preserves_source_component_order(dataset, scalar_first, label):
    state = np.arange(32, dtype=np.float32).reshape(2, 16)
    mapping = _da._BUILDS[dataset].state_mapping
    if scalar_first:
        mapping = dataclasses.replace(
            mapping, scalar_first_quaternion_source_groups=("left_eef_orientation", "right_eef_orientation")
        )
    fig = _timeseries.build_native_figure(state, mapping=mapping, fps=30, label=dataset)
    assert fig.layout.annotations[3].text == label
    np.testing.assert_array_equal(fig.data[3].y, state[:, 3])


def test_feature_indices_are_positions_and_grippers():
    indices = _matching.feature_indices()
    # Unified 16D state: L/R eef position (0:6) + L/R gripper (14:16).
    assert indices.tolist() == [0, 1, 2, 3, 4, 5, 14, 15]


def test_resample_preserves_endpoints_and_length():
    window = np.linspace(0.0, 1.0, 10)[:, None] * np.array([[1.0, -2.0]])
    resampled = _matching._resample(window, 25)
    assert resampled.shape == (25, 2)
    np.testing.assert_allclose(resampled[0], window[0])
    np.testing.assert_allclose(resampled[-1], window[-1])


def test_window_motion_zero_for_static_positive_for_motion():
    static = np.zeros((10, len(_matching.feature_indices())), dtype=np.float32)
    assert _matching._window_motion(static) == 0.0
    moving = static.copy()
    moving[:, 0] = np.linspace(0.0, 2.0, 10)  # move along one EEF-position dim
    assert _matching._window_motion(moving) > 0.0


def test_pairwise_distances_match_bruteforce():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 7)).astype(np.float32)
    b = rng.standard_normal((4, 7)).astype(np.float32)
    got = _matching._pairwise_distances(a, b)
    expected = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_match_ranking_balances_task_reuse_on_both_sides():
    def pair(repo_a: str, episode_a: int, repo_b: str, episode_b: int, distance: float):
        ep_a = types.SimpleNamespace(ds_idx=0, episode_idx=episode_a, repo_name=repo_a)
        ep_b = types.SimpleNamespace(ds_idx=0, episode_idx=episode_b, repo_name=repo_b)
        return _matching.MatchPair(
            a=_matching.Snippet(ds_kind="agibot", ep=ep_a, start=0, length=10),
            b=_matching.Snippet(ds_kind="agibot_beta", ep=ep_b, start=0, length=10),
            distance=distance,
        )

    candidates = [
        pair("agibot/task_1/session_a", 0, "agibot_beta/task_357", 0, 0.1),
        pair("agibot/task_1/session_b", 1, "agibot_beta/task_357", 1, 0.2),
        pair("agibot/task_2/session_a", 0, "agibot_beta/task_352", 0, 0.3),
        pair("agibot/task_3/session_a", 0, "agibot_beta/task_351", 0, 0.4),
    ]

    ranked = _matching._task_diverse_pairs(candidates, top_k=3)

    assert [candidate.distance for candidate in ranked] == [0.1, 0.3, 0.4]
    assert {_matching._task_key(candidate.a.ep.repo_name) for candidate in ranked} == {
        "agibot/task_1",
        "agibot/task_2",
        "agibot/task_3",
    }
    assert {_matching._task_key(candidate.b.ep.repo_name) for candidate in ranked} == {
        "agibot_beta/task_357",
        "agibot_beta/task_352",
        "agibot_beta/task_351",
    }


def test_match_ranking_diversifies_one_side_when_the_other_has_one_task():
    shared_a = types.SimpleNamespace(ds_idx=0, episode_idx=0, repo_name="abc_130k")

    def pair(repo_b: str, episode_b: int, distance: float):
        ep_b = types.SimpleNamespace(ds_idx=0, episode_idx=episode_b, repo_name=repo_b)
        return _matching.MatchPair(
            a=_matching.Snippet(ds_kind="abc", ep=shared_a, start=0, length=10),
            b=_matching.Snippet(ds_kind="agibot_beta", ep=ep_b, start=0, length=10),
            distance=distance,
        )

    ranked = _matching._task_diverse_pairs(
        [
            pair("agibot_beta/task_357", 0, 0.1),
            pair("agibot_beta/task_357", 1, 0.2),
            pair("agibot_beta/task_352", 0, 0.3),
        ],
        top_k=2,
    )

    assert [candidate.b.ep.repo_name for candidate in ranked] == ["agibot_beta/task_357", "agibot_beta/task_352"]


def test_rotation_matrices_identity_and_zero_norm_rejected():
    matrices = _viz3d._rotation_matrices(np.array([[0.0, 0.0, 0.0, 1.0]]))
    np.testing.assert_allclose(matrices[0], np.eye(3), atol=1e-7)
    with pytest.raises(ValueError, match="zero-norm quaternions"):
        _viz3d._rotation_matrices(np.array([[0.0, 0.0, 0.0, 0.0]]))


def test_3d_rejects_noncanonical_gripper_range():
    state = np.zeros((1, 16), dtype=np.float32)
    state[0, 9] = 1.0
    state[0, 13] = 1.0
    state[0, 14:16] = [0.5, 1.2]
    with pytest.raises(ValueError, match=r"canonical \[0, 1\]"):
        _viz3d.build_figure(state, state, label_a="A", label_b="B")


def test_triad_at_identity_axis_aligned():
    point = np.array([1.0, 2.0, 3.0])
    segments = _viz3d._triad_at(point, np.eye(3), length=2.0)
    # x/y/z axis segments run from `point` to point + length along each world axis.
    assert segments[0] == ([1.0, 3.0], [2.0, 2.0], [3.0, 3.0])
    assert segments[1] == ([1.0, 1.0], [2.0, 4.0], [3.0, 3.0])
    assert segments[2] == ([1.0, 1.0], [2.0, 2.0], [3.0, 5.0])


def test_recenter_zeros_arm_mean():
    rng = np.random.default_rng(1)
    state = rng.standard_normal((20, 16)).astype(np.float32)
    centered = _viz3d._recenter(state)
    arm_mean = np.concatenate(
        [_viz3d._slice(centered, "left_eef_position"), _viz3d._slice(centered, "right_eef_position")], axis=0
    ).mean(axis=0)
    np.testing.assert_allclose(arm_mean, np.zeros(3), atol=1e-5)


def test_build_figure_animation_is_cumulative():
    rng = np.random.default_rng(2)

    def synth(num_frames: int) -> np.ndarray:
        state = np.zeros((num_frames, 16), dtype=np.float32)  # arms-only 16D state
        state[:, 0:6] = np.cumsum(0.02 * rng.standard_normal((num_frames, 6)), axis=0)
        state[:, 9] = 1.0  # left eef quat = identity (nonzero norm)
        state[:, 13] = 1.0  # right eef quat = identity
        return state

    state_a, state_b = synth(40), synth(30)
    fig = _viz3d.build_figure(state_a, state_b, label_a="A", label_b="B")
    assert len(fig.frames) == 40  # max(40, 30)
    # Trail (trace 0) grows by one point per frame.
    assert len(fig.frames[5].data[0].x) == 6
    assert len(fig.frames[20].data[0].x) == 21
    fig2 = _viz3d.build_figure(state_a, state_b, label_a="A", label_b="B", overlay=True, recenter=True)
    assert len(fig2.frames) == 40


def test_dim_ranges_cover_unified_state():
    ranges = _da.dim_ranges(_da.UNIFIED_STATE_SPEC)
    assert ranges["left_eef_position"] == (0, 3)
    assert ranges["right_eef_orientation"] == (10, 14)
    assert ranges["right_gripper"] == (15, 16)
    assert "base_position" not in ranges  # base is not in the (arms-only) state


# ---------------------------------------------------------------------------
# mapping_builder: derivation + codegen
# ---------------------------------------------------------------------------
def test_codegen_targets_name_existing_unified_space_mappings():
    """Generated corrections are drop-in overrides, so every target must name a mapping that exists."""
    for dataset, target in _mb.MAPPING_TARGETS.items():
        assert isinstance(getattr(_sas, target.state_mapping_name, None), _sas.ActionSpaceMapping), dataset
        assert isinstance(getattr(_sas, target.action_mapping_name, None), _sas.ActionSpaceMapping), dataset


def test_derive_position_signed_permutation_and_units():
    # dataset x -> canonical +y, dataset y -> canonical -x, z -> z; positions in mm.
    axis_answers = {
        "left_pos_x": "+y",
        "left_pos_y": "-x",
        "left_pos_z": "+z",
        "right_pos_x": "+x",
        "right_pos_y": "+y",
        "right_pos_z": "+z",
        "left_rot_x": "+x",
        "left_rot_y": "+y",
        "left_rot_z": "+z",
        "right_rot_x": "+x",
        "right_rot_y": "+y",
        "right_rot_z": "+z",
    }
    derived = _mb.derive_corrections(
        axis_answers=axis_answers,
        units={"left": "mm", "right": "m"},
        gripper_open_extreme={"left": "min", "right": "max"},
        gripper_ranges={"left": (-1.0, 1.0), "right": (0.0, 1.0)},
    )
    left_position = derived.arm["left_eef_position"]
    assert left_position.axis_perm == (1, 0, 2)
    assert left_position.axis_sign == (-1.0, 1.0, 1.0)
    assert abs(left_position.scale - 0.001) < 1e-12
    # gripper: open at the MIN extreme -> flip so min maps to 1 (open).
    assert derived.arm["left_gripper"].flip is True
    assert derived.arm["right_gripper"].flip is False


def test_derive_raises_on_non_bijective_identifications():
    axis_answers = {f"left_pos_{n}": "+x" for n in "xyz"}  # all three map to canonical x
    axis_answers.update({f"left_rot_{n}": f"+{n}" for n in "xyz"})
    axis_answers.update({f"right_pos_{n}": f"+{n}" for n in "xyz"})
    axis_answers.update({f"right_rot_{n}": f"+{n}" for n in "xyz"})
    with pytest.raises(ValueError, match="bijection"):
        _mb.derive_corrections(
            axis_answers=axis_answers,
            units={"left": "m", "right": "m"},
            gripper_open_extreme={"left": "max", "right": "max"},
            gripper_ranges={"left": (0.0, 1.0), "right": (0.0, 1.0)},
        )


def test_codegen_roundtrip_produces_canonical_output():
    # A swap (dataset x<->y with sign) + mm units; exec the emitted code and verify the
    # rebuilt mapping yields canonical output on a misaligned source vector.
    axis_answers = {
        "left_pos_x": "+y",
        "left_pos_y": "-x",
        "left_pos_z": "+z",
        "right_pos_x": "+x",
        "right_pos_y": "+y",
        "right_pos_z": "+z",
        "left_rot_x": "+y",
        "left_rot_y": "-x",
        "left_rot_z": "+z",
        "right_rot_x": "+x",
        "right_rot_y": "+y",
        "right_rot_z": "+z",
    }
    derived = _mb.derive_corrections(
        axis_answers=axis_answers,
        units={"left": "mm", "right": "mm"},
        gripper_open_extreme={"left": "min", "right": "min"},
        gripper_ranges={"left": (-1.0, 1.0), "right": (-1.0, 1.0)},
    )
    target = _mb.MAPPING_TARGETS["robocoin"]
    code = _mb.emit_mapping_code(dataset_label="RoboCOIN", target=target, derived=derived, provenance="demos")
    namespace = dict(vars(_sas))
    exec(code, namespace)  # exercising the generated drop-in is the point of this test
    mapping = namespace["ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D"]
    source = np.zeros((1, 16), dtype=np.float32)
    source[0, 0:3] = [2000.0, 3000.0, 4000.0]  # RoboCOIN left eef position (mm)
    out = mapping.apply_mapping_np(source)
    # unified left_eef_position (0:3) should be canonical [-dy, dx, dz] * 0.001.
    np.testing.assert_allclose(out[0, 0:3], [-3.0, 2.0, 4.0], atol=1e-5)


def test_xarm_native_projection_rebuilds_quaternions():
    # The xarm loader projects native 20D `[pos(3), rot6d(6), grip(1)] x2` into the 16D quat
    # layout `[left_pos, left_quat, left_grip, right_pos, right_quat, right_grip]`.
    left_rotation = Rotation.from_euler("xyz", [0.2, -0.4, 0.5]).as_matrix()
    right_rotation = Rotation.from_euler("xyz", [-0.1, 0.3, 1.2]).as_matrix()
    left_pos, right_pos = np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6])
    left_grip, right_grip = 100.0, 800.0
    native = np.concatenate(
        [
            left_pos,
            left_rotation[:, 0],
            left_rotation[:, 1],
            [left_grip],
            right_pos,
            right_rotation[:, 0],
            right_rotation[:, 1],
            [right_grip],
        ]
    ).astype(np.float32)
    assert native.shape == (20,)

    out = XarmRealLeRobotDataset._project_native_20d_to_16d(native)
    assert out.shape == (16,)
    np.testing.assert_allclose(out[0:3], left_pos, atol=1e-6)
    np.testing.assert_allclose(out[7:8], [left_grip], atol=1e-6)
    np.testing.assert_allclose(out[8:11], right_pos, atol=1e-6)
    np.testing.assert_allclose(out[15:16], [right_grip], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(out[3:7]), 1.0, atol=1e-6)
    np.testing.assert_allclose(Rotation.from_quat(out[3:7]).as_matrix(), left_rotation, atol=1e-5)
    np.testing.assert_allclose(Rotation.from_quat(out[11:15]).as_matrix(), right_rotation, atol=1e-5)
    # The projection vectorizes over leading dims (whole-episode and per-frame windows).
    assert XarmRealLeRobotDataset._project_native_20d_to_16d(np.stack([native, native])).shape == (2, 16)


def test_corrections_json_roundtrip():
    derived = _mb.derive_corrections(
        axis_answers={
            f"{arm}_{kind}_{n}": f"+{n}" for arm in ("left", "right") for kind in ("pos", "rot") for n in "xyz"
        },
        units={"left": "m", "right": "m"},
        gripper_open_extreme={"left": "max", "right": "min"},
        gripper_ranges={"left": (0.0, 1.0), "right": (-1.0, 1.0)},
    )
    payload = _mb.corrections_to_json(derived)
    state_corrections, action_corrections = _mb.corrections_from_json(payload)
    assert state_corrections["left_gripper"].flip is False
    assert state_corrections["right_gripper"].flip is True
    assert state_corrections["left_eef_orientation"].kind == "quaternion"
    assert "left_eef_position" in action_corrections


def test_axis_targets_cover_both_arms_and_world_axes():
    targets = _axis.axis_targets()
    assert len(targets) == 12  # 2 arms x (3 positions + 3 rotations)
    keys = [t.key for t in targets]
    assert keys[:3] == ["left_pos_x", "left_pos_y", "left_pos_z"]
    assert {"left_rot_z", "right_rot_x", "right_pos_y"}.issubset(keys)


def test_rotation_summary_identifies_clean_single_axis_spin():
    matrices = np.stack([Rotation.from_euler("z", angle).as_matrix() for angle in np.linspace(0.0, 1.2, 30)])
    total_angle, consistency, signed_axis = _axis._rotation_summary(matrices)
    assert consistency > 0.99  # a pure spin -> perfectly consistent axis
    assert abs(signed_axis[2]) > 10 * max(abs(signed_axis[0]), abs(signed_axis[1]))  # axis ~= world z
    np.testing.assert_allclose(total_angle, 1.2, atol=1e-6)


def test_rotation_window_summary_matches_per_window_reference():
    # The prefix-sum fast path (used by isolate_axes) must reproduce the per-window reference
    # `_rotation_summary` exactly, for arbitrary windows of a wobbly trajectory.
    rng = np.random.default_rng(0)
    current = np.eye(3)
    frames = [current]
    for step in rng.normal(0.0, 0.05, size=(400, 3)):
        current = Rotation.from_rotvec(step).as_matrix() @ current
        frames.append(current)
    matrices = np.stack(frames)
    angle_cumsum, rotvec_cumsum = _axis._rotation_step_cumsums(matrices)
    for start, length in [(0, 24), (50, 24), (137, 45), (len(matrices) - 24, 24), (0, len(matrices))]:
        ref = _axis._rotation_summary(matrices[start : start + length])
        fast = _axis._rotation_window_summary(angle_cumsum, rotvec_cumsum, start, length)
        np.testing.assert_allclose(ref[0], fast[0], atol=1e-9)
        np.testing.assert_allclose(ref[1], fast[1], atol=1e-9)
        np.testing.assert_allclose(ref[2], fast[2], atol=1e-9)


def _synthetic_isolation_state(num_frames: int) -> np.ndarray:
    """Left EEF translates +x; right EEF spins about world z; everything else held still."""
    unified = np.zeros((num_frames, 16), dtype=np.float32)
    unified[:, 9] = 1.0  # left eef quat (xyzw) = identity
    unified[:, 0] = np.linspace(0.0, 0.3, num_frames)  # left eef +x ramp
    unified[:, 10:14] = np.stack(
        [Rotation.from_euler("z", angle).as_quat() for angle in np.linspace(0.0, 1.5, num_frames)]
    )
    return unified


def test_isolate_axes_picks_the_moving_axis():
    accessor = _ConstantStateAccessor(_synthetic_isolation_state(40))
    episode = types.SimpleNamespace(fps=20.0, ds_idx=0, repo_name="agibot/IL/Env/task_0/s0")
    best = _axis.isolate_axes(accessor, [episode], window_seconds=1.0, stride_seconds=0.5, rotation_window_seconds=0.5)

    # The translating axis wins over its static siblings and reports a + direction.
    assert best["left_pos_x"][0].direction > 0
    assert best["left_pos_x"][0].score > best["left_pos_y"][0].score
    # The world-z spin scores highest among the right-arm rotation targets.
    assert best["right_rot_z"][0].score > best["right_rot_x"][0].score
    assert best["right_rot_z"][0].score > best["right_rot_y"][0].score


def test_isolate_axes_prefers_positive_rotation_direction():
    # An episode that first spins -z (frames 0..30) then +z (frames 40..80) about world z. Both
    # are clean single-axis spins; the demoted negative-sense window must lose, so the chosen
    # right_rot_z clip rotates the positive way (direction > 0) and the form gets one signed answer.
    unified = np.zeros((90, 16), dtype=np.float32)
    unified[:, 9] = 1.0  # left eef identity quat
    unified[0:30, 10:14] = np.stack([Rotation.from_euler("z", angle).as_quat() for angle in np.linspace(0.0, -1.2, 30)])
    unified[30:90, 10:14] = np.stack([Rotation.from_euler("z", angle).as_quat() for angle in np.linspace(0.0, 1.2, 60)])
    accessor = _ConstantStateAccessor(unified)
    episode = types.SimpleNamespace(fps=30.0, ds_idx=0, repo_name="agibot/IL/Env/task_0/s0")
    best = _axis.isolate_axes(accessor, [episode], window_seconds=1.0, stride_seconds=0.2, rotation_window_seconds=0.6)
    # The positive-sense spin wins, and every shown clip shares that one direction (the form's
    # per-axis answer is signed, so a mix of +z and -z demos couldn't be labelled).
    assert all(window.direction > 0 for window in best["right_rot_z"])
    assert not any(window.direction_is_negative_fallback for window in best["right_rot_z"])


def test_isolate_axes_flags_negative_fallback_when_no_positive_motion():
    # Left EEF translates only toward -x (never +x). The "+x" axis must still surface a clip, but
    # every shown window must be tagged a negative-direction fallback so the form can warn the human
    # the demo shows the OPPOSITE direction (otherwise the "+x" answer would be sign-inverted).
    unified = np.zeros((40, 16), dtype=np.float32)
    unified[:, 9] = 1.0  # left eef identity quat
    unified[:, 13] = 1.0  # right eef identity quat
    unified[:, 0] = np.linspace(0.0, -0.3, 40)  # left eef -x ramp only (no +x anywhere)
    accessor = _ConstantStateAccessor(unified)
    episode = types.SimpleNamespace(fps=20.0, ds_idx=0, repo_name="agibot/IL/Env/task_0/s0")
    best = _axis.isolate_axes(accessor, [episode], window_seconds=1.0, stride_seconds=0.5, rotation_window_seconds=0.5)
    windows = best["left_pos_x"]
    assert windows  # the axis still appears (so the form can show + warn, not silently omit it)
    assert all(window.direction < 0 for window in windows)
    assert all(window.direction_is_negative_fallback for window in windows)


def test_isolate_axes_prefers_positive_even_when_negative_is_cleaner():
    # A large, clean -x translation and a smaller +x one in the same episode. The +x sense must
    # still be chosen (it exists), and never flagged a fallback — a cleaner -x must not hijack the
    # "+x" slot.
    unified = np.zeros((80, 16), dtype=np.float32)
    unified[:, 9] = 1.0
    unified[:, 13] = 1.0
    unified[0:40, 0] = np.linspace(0.0, -0.8, 40)  # big clean -x
    unified[40:80, 0] = -0.8 + np.linspace(0.0, 0.2, 40)  # smaller +x
    accessor = _ConstantStateAccessor(unified)
    episode = types.SimpleNamespace(fps=20.0, ds_idx=0, repo_name="agibot/IL/Env/task_0/s0")
    best = _axis.isolate_axes(accessor, [episode], window_seconds=1.0, stride_seconds=0.25, rotation_window_seconds=0.5)
    windows = best["left_pos_x"]
    assert all(window.direction > 0 for window in windows)
    assert not any(window.direction_is_negative_fallback for window in windows)


def test_isolate_axes_ranks_clips_from_different_tasks_first():
    # Two leaves of the SAME task plus one leaf of a different task all translate left-x. The
    # leading two clips must come from the two *tasks* (not two leaves of the first task) — the
    # diversity key is the task, since AgiBot splits one task across session-range leaves.
    accessor = _ConstantStateAccessor(_synthetic_isolation_state(40))
    episodes = [
        types.SimpleNamespace(fps=20.0, ds_idx=0, repo_name="agibot/IL/Env/task_4603/s0"),
        types.SimpleNamespace(fps=20.0, ds_idx=1, repo_name="agibot/IL/Env/task_4603/s1"),
        types.SimpleNamespace(fps=20.0, ds_idx=2, repo_name="agibot/IL/Env/task_4542/s0"),
    ]
    ranked = _axis.isolate_axes(accessor, episodes, window_seconds=1.0, stride_seconds=0.5, rotation_window_seconds=0.5)
    leading_two = ranked["left_pos_x"][:2]
    tasks = {window.ep.repo_name.rsplit("/", 1)[0] for window in leading_two}
    assert tasks == {"agibot/IL/Env/task_4603", "agibot/IL/Env/task_4542"}


def test_isolate_axes_rotation_clips_share_visible_spin_direction():
    # One episode that pitches the wrist about world y one way (frames 0..45) then the opposite
    # way (frames 45..90). The world-x rotation component is ~0 throughout, so the scalar on-axis
    # sign would let both pitch directions through for `right_rot_x`; the full rotation-vector
    # filter must keep only windows whose visible spin agrees with the best one.
    unified = np.zeros((90, 16), dtype=np.float32)
    unified[:, 9] = 1.0  # left eef identity quat
    unified[0:45, 10:14] = np.stack([Rotation.from_euler("y", angle).as_quat() for angle in np.linspace(0.0, 1.2, 45)])
    unified[45:90, 10:14] = np.stack(
        [Rotation.from_euler("y", angle).as_quat() for angle in np.linspace(1.2, -1.2, 45)]
    )
    accessor = _ConstantStateAccessor(unified)
    episode = types.SimpleNamespace(fps=30.0, ds_idx=0, repo_name="agibot/IL/Env/task_0/s0")
    ranked = _axis.isolate_axes(
        accessor, [episode], window_seconds=1.0, stride_seconds=0.15, rotation_window_seconds=0.5
    )
    # Every shown clip (for any rotation key) must spin the same visible way as that key's best.
    for key in ("right_rot_x", "right_rot_y", "right_rot_z"):
        best_vector = np.asarray(max(ranked[key], key=lambda window: window.score).axis_vector)
        assert all(float(np.dot(np.asarray(window.axis_vector), best_vector)) >= 0 for window in ranked[key])


def test_motion_floor_prefers_moving_window_over_clean_static_one():
    # Window A: a tiny but perfectly-clean left-x motion (huge isolation ratio).
    # Window B: a large left-x motion where the right arm also moves (lower ratio, real motion).
    unified = np.zeros((90, 16), dtype=np.float32)
    unified[:, 9] = unified[:, 13] = 1.0  # identity eef quats
    unified[0:30, 0] = np.linspace(0.0, 0.05, 30)  # left eef x: clean + tiny
    unified[40:90, 0] = np.linspace(0.0, 0.5, 50)  # left eef x: large
    unified[40:90, 3] = np.linspace(0.0, 0.6, 50)  # right eef x moves more (less isolated)
    accessor = _ConstantStateAccessor(unified)
    episode = types.SimpleNamespace(fps=30.0, ds_idx=0, repo_name="agibot/IL/Env/task_0/s0")

    ratio_only = _axis.isolate_axes(
        accessor,
        [episode],
        window_seconds=1.0,
        stride_seconds=0.3,
        rotation_window_seconds=0.5,
        motion_floor_fraction=0.0,
    )
    with_floor = _axis.isolate_axes(
        accessor, [episode], window_seconds=1.0, stride_seconds=0.3, rotation_window_seconds=0.5
    )
    assert ratio_only["left_pos_x"][0].direction < 0.1  # pure ratio crowns the clean static window
    assert with_floor["left_pos_x"][0].direction > 0.25  # the floor forces the genuinely-moving window
    # An axis that never moves (left y) is surfaced but flagged.
    assert "near-static" in with_floor["left_pos_y"][0].detail


def test_task_diverse_specs_keeps_every_task_under_the_cap():
    # AgiBot discovery emits all of one task's shards before the next task's; a head truncation
    # would drop the later task. The round-robin cap must keep both tasks represented.
    specs = [types.SimpleNamespace(name=f"agibot/IL/Env/task_4542/s{i}") for i in range(27)]
    specs += [types.SimpleNamespace(name=f"agibot/RI/Env/task_4603/s{i}") for i in range(3)]
    selected = _da._task_diverse_specs(specs, max_specs=8)
    tasks = [spec.name.split("/")[-2] for spec in selected]
    assert len(selected) == 8
    assert tasks.count("task_4603") == 3  # the small task is fully kept, not dropped

    # RoboCOIN specs share the `robocoin/` task slot, so they collapse to one group and the cap
    # preserves the original distinct-repo head order.
    repos = [types.SimpleNamespace(name=f"robocoin/Repo_{i}") for i in range(10)]
    assert [s.name for s in _da._task_diverse_specs(repos, 3)] == [f"robocoin/Repo_{i}" for i in range(3)]


def test_robocoin_family_diverse_specs_includes_every_family_before_repeating():
    specs = []
    for family, count in (("Cobot_Magic", 6), ("Split_aloha", 3)):
        specs.extend(
            types.SimpleNamespace(name=f"robocoin/{family}_task_{index}", repo_id=f"{family}_task_{index}")
            for index in range(count)
        )

    selected = _da._robocoin_family_diverse_specs(specs, max_specs=5)
    families = [_da.robot_type_from_repo_id(spec.repo_id) for spec in selected]

    assert len(selected) == 5
    assert set(families[:2]) == {"Cobot_Magic", "Split_aloha"}
    assert (
        max(families.count(family) for family in set(families))
        - min(families.count(family) for family in set(families))
        <= 1
    )


def test_gripper_extremes_recovers_min_and_max_frames():
    unified = _synthetic_isolation_state(40)
    unified[:, 14] = np.linspace(-0.2, 0.9, 40)  # left gripper ramps low -> high
    accessor = _ConstantStateAccessor(unified)
    episode = types.SimpleNamespace(fps=20.0)
    lowest, highest = _axis.gripper_extremes(accessor, [episode], "left")
    assert (lowest.frame, highest.frame) == (0, 39)
    assert lowest.value < highest.value


# ---------------------------------------------------------------------------
# data_access: chunk-wise delta across the 16D-state / 20D-action layouts
# ---------------------------------------------------------------------------
def _rotation_6d(rotation: Rotation) -> np.ndarray:
    """The 6D encoding the unified action carries: the rotation matrix's first two columns."""
    matrix = rotation.as_matrix()
    return np.concatenate([matrix[:, 0], matrix[:, 1]])


def _state_and_action(state_rotation: Rotation, action_rotation: Rotation) -> tuple[np.ndarray, np.ndarray]:
    """One frame of unified state [T, 16] and absolute unified action [T, 20], both arms alike."""
    state = np.zeros((1, 16), dtype=np.float32)
    state[0, 0:3] = [0.1, 0.2, 0.3]  # left position
    state[0, 3:6] = [0.4, 0.5, 0.6]  # right position
    state[0, 6:10] = state_rotation.as_quat()  # left xyzw
    state[0, 10:14] = state_rotation.as_quat()  # right xyzw
    state[0, 14:16] = [0.25, 0.75]  # grippers

    action = np.zeros((1, 20), dtype=np.float32)
    action[0, 0:3] = [0.15, 0.2, 0.3]  # left position, +5 cm in x
    action[0, 3:6] = [0.4, 0.5, 0.6]  # right position, unchanged
    action[0, 6:12] = _rotation_6d(action_rotation)
    action[0, 12:18] = _rotation_6d(action_rotation)
    action[0, 18:20] = [0.9, 0.1]  # grippers
    return state, action


def test_chunk_delta_offsets_positions_but_leaves_grippers_absolute():
    rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.1])
    state, action = _state_and_action(rotation, rotation)
    delta = _da._chunk_wise_delta_at_horizon(action, state, 0)

    np.testing.assert_allclose(delta[0, 0:3], [0.05, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(delta[0, 3:6], [0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(delta[0, 18:20], [0.9, 0.1], atol=1e-5)


def test_chunk_delta_composes_rotations_rather_than_subtracting_them():
    # An action whose orientation equals the state's is a zero *rotation*, which in the 6D
    # encoding is the identity matrix's first two columns — not an all-zero block, which is what
    # componentwise subtraction would produce (and is not a rotation at all).
    rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.1])
    state, action = _state_and_action(rotation, rotation)
    delta = _da._chunk_wise_delta_at_horizon(action, state, 0)

    identity_6d = _rotation_6d(Rotation.identity())
    np.testing.assert_allclose(delta[0, 6:12], identity_6d, atol=1e-5)
    np.testing.assert_allclose(delta[0, 12:18], identity_6d, atol=1e-5)


def test_action_decode_recovers_complete_absolute_eef_target():
    state, action = _state_and_action(
        Rotation.from_euler("xyz", [0.3, -0.2, 0.1]), Rotation.from_euler("xyz", [-0.4, 0.15, 0.9])
    )
    delta = _da._chunk_wise_delta_at_horizon(action, state, 0)
    decoded = _da._decode_chunk_delta_at_horizon(delta, state)
    target = _da._absolute_action_to_state(decoded)

    np.testing.assert_allclose(target[0, 0:6], action[0, 0:6], atol=1e-6)
    np.testing.assert_allclose(
        Rotation.from_quat(target[0, 6:10]).as_matrix(),
        Rotation.from_quat(_sas.rot6d_to_quat_xyzw_np(action[0, 6:12])).as_matrix(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        Rotation.from_quat(target[0, 10:14]).as_matrix(),
        Rotation.from_quat(_sas.rot6d_to_quat_xyzw_np(action[0, 12:18])).as_matrix(),
        atol=1e-6,
    )
    np.testing.assert_allclose(target[0, 14:16], action[0, 18:20], atol=1e-6)


def test_alignment_specs_keep_truncated_transitions(monkeypatch):
    spec = _da._lerobot_rl_dataset.LeRobotDatasetSpec(name="yam", repo_id="yam", weight=1.0, root="/unused")
    monkeypatch.setattr(_da, "discover_molmo_yam_specs", lambda *_args, **_kwargs: (spec,))

    resolved = _da.DatasetAccessor._resolve_specs(
        "yam",
        dataset_root="/unused",
        split="train",
        only_names=None,
        task_id_filter=None,
        paradigms=None,
        max_specs=None,
    )

    assert resolved[0].mask_value_loss_on_truncation


# ---------------------------------------------------------------------------
# viz3d: canonical target-space glyphs and complete action targets
# ---------------------------------------------------------------------------
def test_gripper_glyph_draws_approach_jaw_and_up_along_the_orientation_columns():
    matrix = Rotation.from_euler("xyz", [0.4, -0.7, 1.1]).as_matrix()
    point = np.array([0.1, -0.2, 0.3])
    traces = _viz3d._gripper_glyph_traces(point, matrix, 2.0, "scene", "legend", open_fraction=1.0)

    def direction(trace):
        segment = np.array([trace.x[1] - trace.x[0], trace.y[1] - trace.y[0], trace.z[1] - trace.z[0]])
        return segment / np.linalg.norm(segment)

    palm_rail, left_finger, right_finger, up_post = traces
    np.testing.assert_allclose(direction(left_finger), matrix[:, 0], atol=1e-12)
    np.testing.assert_allclose(direction(right_finger), matrix[:, 0], atol=1e-12)
    np.testing.assert_allclose(direction(palm_rail), matrix[:, 1], atol=1e-12)
    np.testing.assert_allclose(direction(up_post), matrix[:, 2], atol=1e-12)
    np.testing.assert_allclose([up_post.x[0], up_post.y[0], up_post.z[0]], point, atol=1e-12)


def test_canonical_glyph_geometry_is_independent_of_dataset_label():
    state, _ = _state_and_action(Rotation.from_euler("xyz", [0.2, -0.4, 0.7]), Rotation.identity())
    fig = _viz3d.build_figure(state, state, label_a="AgiBot", label_b="YAM")
    traces_per_arm = 9
    traces_per_dataset = 2 * traces_per_arm
    for trace_a, trace_b in zip(
        fig.data[5:9],
        fig.data[traces_per_dataset + 5 : traces_per_dataset + 9],
        strict=True,
    ):
        np.testing.assert_allclose(trace_a.x, trace_b.x)
        np.testing.assert_allclose(trace_a.y, trace_b.y)
        np.testing.assert_allclose(trace_a.z, trace_b.z)


def test_3d_action_target_includes_absolute_position_rotation_and_gripper():
    state, action = _state_and_action(Rotation.identity(), Rotation.from_euler("z", np.pi / 2))
    target = _da._absolute_action_to_state(action)
    fig = _viz3d.build_figure(
        state,
        state,
        label_a="A",
        label_b="B",
        action_target_a=target,
        action_target_b=target,
    )

    connector = fig.data[9]
    np.testing.assert_allclose([connector.x[-1], connector.y[-1], connector.z[-1]], target[0, 0:3])
    target_x_axis = fig.data[11]
    target_matrix = Rotation.from_quat(target[0, 6:10]).as_matrix()
    rendered_axis = np.array([target_x_axis.x[-1], target_x_axis.y[-1], target_x_axis.z[-1]]) - target[0, 0:3]
    np.testing.assert_allclose(rendered_axis / np.linalg.norm(rendered_axis), target_matrix[:, 0], atol=1e-6)
    assert len(fig.data[14:18]) == 4  # target glyph, actuated by the action gripper command
