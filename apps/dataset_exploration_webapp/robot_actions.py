"""The robots of the Atlas's datasets, placed in the frame of each dataset's unified poses.

Training reads every dataset's state and actions as gripper poses in the unified bimanual spaces
(`unified_state_action_spaces`): per arm a grasp point and gripper axes (approach, jaw, up) in a frame of the
dataset's own, the one its loader projects into. `robot_rig` names, for a dataset and one of its sources, the arm
model of `robot_models.ARM_SPECS` that draws each arm and the transform that places the arm's base in that frame, so
a unified pose can be drawn on the robot by inverse kinematics (`ArmModel.solve_ik` on the pose moved into the arm's
base frame).

Each base is derived rather than restated: it is the rigid transform that takes the arm model's grasp pose at its home
joints onto the grasp pose the dataset's own projection gives for the same joints (the loader's forward kinematics or
recorded-pose conversion, then its unified state mapping). `robot_rig` checks the transform at a second set of joints,
so an arm model and a projection that disagree fail at once instead of drawing a shifted robot.

`sample_scene_page` draws a training sample's unified state and action chunk on a rig, each arm posed by IK in its
base frame.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

import optimist.shared.robot_scene_page as robot_scene_page
import optimist_core.agibot_g1_kinematics as agibot_g1_kinematics
import optimist_core.agibot_g2_kinematics as agibot_g2_kinematics
import optimist_core.agilex_aloha_kinematics as agilex_aloha_kinematics
import optimist_core.array_typing as at
import optimist_core.robot_models as robot_models
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_core.yam_kinematics as yam_kinematics
import optimist_data.fineart_lerobot_dataset as fineart_lerobot_dataset
import optimist_data.realsource_lerobot_dataset as realsource_lerobot_dataset
import optimist_data.robomind2_lerobot_dataset as robomind2_lerobot_dataset

Side = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")
# The dataset kinds `robot_rig` draws (`index.dataset_kinds`: each sub-dataset's `assets.asset_id`).
DATASET_KINDS: tuple[str, ...] = (
    "robocoin",
    "agibot_world",
    "agibot_world_2026",
    "molmo_yam",
    "abc_130k",
    "agibot_beta",
    "worldengine",
    "robomind2",
    "realsource",
    "fineart",
)
# The kinds whose arms are I2RT YAMs, placed by a `yam_kinematics.YamEefCalibration`.
YAM_DATASET_KINDS: tuple[str, ...] = ("molmo_yam", "abc_130k", "worldengine")

# A projection from one arm's joints to its grasp point and gripper axes (columns approach, jaw, up) in the dataset's
# unified frame.
type GraspPoseProjection = Callable[
    [at.Float[np.ndarray, " arm_joints"]], tuple[at.Float[np.ndarray, " 3"], at.Float[np.ndarray, "3 3"]]
]

# The largest disagreement `robot_rig` accepts between an arm model on its base and the dataset's projection.
_MAX_PLACEMENT_POSITION_ERROR_M = 1e-4
_MAX_PLACEMENT_ROTATION_ERROR_DEG = 0.01
# How far from home the second check pose moves each joint (rad, or m for prismatic joints).
_CHECK_JOINT_OFFSET = 0.3


@dataclasses.dataclass(frozen=True)
class ArmPlacement:
    """One arm: its `robot_models.ARM_SPECS` name and its base frame's pose in the dataset's unified frame (the
    transform that maps base-frame points to unified-frame points)."""

    arm_spec: str
    base_transform: at.Float[np.ndarray, "4 4"]


@dataclasses.dataclass(frozen=True)
class RobotRig:
    """The robot of one dataset source.

    `estimated_placement` is True where the arms' bases come from an estimate the data does not confirm (the data
    configs' `has_estimated_arm_placement`), and `schematic` where the arm model is drawn from its joints alone because
    its maker publishes no meshes MuJoCo reads (AgiBot G1).
    """

    robot: str
    arms: Mapping[Side, ArmPlacement]
    estimated_placement: bool
    schematic: bool


# How far past a description's joint limits IK may go (rad). RoboCOIN's AgileX arms rest up to ~0.03 rad past the
# PiPER's limits; clipped to them, IK misses those recorded poses by up to 12 mm and 1.2 degrees.
IK_JOINT_LIMIT_MARGIN = 0.05


@functools.cache
def arm_model(arm_spec: str) -> robot_models.ArmModel:
    """The arm model of `robot_models.ARM_SPECS[arm_spec]` with `IK_JOINT_LIMIT_MARGIN`, loaded once per process."""
    return robot_models.ArmModel(robot_models.ARM_SPECS[arm_spec], joint_limit_margin=IK_JOINT_LIMIT_MARGIN)


def _mapped_grasp_pose(
    mapping: state_action_spaces.ActionSpaceMapping,
    side: Side,
    position: at.Float[np.ndarray, " 3"],
    quaternion_xyzw: at.Float[np.ndarray, " 4"],
) -> tuple[at.Float[np.ndarray, " 3"], at.Float[np.ndarray, "3 3"]]:
    """One arm's grasp pose in `mapping`'s source space moved into the unified state space: the grasp point and
    gripper axes."""
    source_groups = {dimension.name: dimension for dimension in mapping.source_spec.dimensions}
    source = np.zeros(mapping.source_spec.total_dim)
    # The other arm sits at the origin with the identity orientation.
    for arm in SIDES:
        orientation_group = source_groups[f"{arm}_eef_orientation"]
        source[orientation_group.start_idx : orientation_group.end_idx] = (0.0, 0.0, 0.0, 1.0)
    position_group = source_groups[f"{side}_eef_position"]
    orientation_group = source_groups[f"{side}_eef_orientation"]
    source[position_group.start_idx : position_group.end_idx] = position
    source[orientation_group.start_idx : orientation_group.end_idx] = quaternion_xyzw
    target = mapping.apply_mapping_np(source[None])[0]
    target_groups = {dimension.name: dimension for dimension in mapping.target_spec.dimensions}
    position_group = target_groups[f"{side}_eef_position"]
    orientation_group = target_groups[f"{side}_eef_orientation"]
    return (
        target[position_group.start_idx : position_group.end_idx],
        Rotation.from_quat(target[orientation_group.start_idx : orientation_group.end_idx]).as_matrix(),
    )


def _bimanual_vector(side: Side, arm_values: at.Float[np.ndarray, " arm_values"]) -> at.Float[np.ndarray, " both_arms"]:
    """One arm's values placed in a left-then-right vector of both arms, the other arm's values at zero."""
    zeros = np.zeros(len(arm_values))
    return np.concatenate([arm_values, zeros] if side == "left" else [zeros, arm_values])


def _agilex_projection(side: Side) -> GraspPoseProjection:
    def project(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        position, quaternion = agilex_aloha_kinematics.gripper_pose(joints, side)
        return _mapped_grasp_pose(
            state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D, side, position, quaternion
        )

    return project


def _agibot_g2_projection(side: Side) -> GraspPoseProjection:
    def project(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        position, quaternion = agibot_g2_kinematics.forward_kinematics(joints, side)
        return _mapped_grasp_pose(state_action_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D, side, position, quaternion)

    return project


def _agibot_g1_projection(side: Side, waist_pitch_lift: at.Float[np.ndarray, " 2"]) -> GraspPoseProjection:
    """AgiBot Beta's state: the recorded link7 pose (the data-collection model's FK at the measured waist, moved by
    `RECORDED_END_POSITION_OFFSET` into the frame AgiBot records it in), turned into the 120s gripper's pose."""

    def project(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        link7 = agibot_g1_kinematics.link7_poses(_bimanual_vector(side, joints), waist_pitch_lift, side)
        position, quaternion = agibot_g1_kinematics.gripper_poses_from_link7(
            link7[:3, 3] + agibot_g1_kinematics.RECORDED_END_POSITION_OFFSET,
            Rotation.from_matrix(link7[:3, :3]).as_quat(),
            "120s",
        )
        return _mapped_grasp_pose(state_action_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D, side, position, quaternion)

    return project


def _yam_projection(side: Side, calibration: yam_kinematics.YamEefCalibration) -> GraspPoseProjection:
    forward_kinematics = yam_kinematics.YamForwardKinematics()

    def project(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        projected = yam_kinematics.joints_to_bimanual_eef(
            _bimanual_vector(side, np.concatenate([joints, [1.0]])), forward_kinematics, calibration
        )
        block = projected[:8] if side == "left" else projected[8:]
        return _mapped_grasp_pose(state_action_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D, side, block[:3], block[3:7])

    return project


def _shared_frame_projection(
    side: Side,
    gripper_pose: Callable[
        [at.Float[np.ndarray, "rows arm_joints"], str],
        tuple[at.Float[np.ndarray, "rows 3"], at.Float[np.ndarray, "rows 4"]],
    ],
) -> GraspPoseProjection:
    """A loader whose `gripper_pose(joints, side)` returns grasp points and xyzw gripper-axes quaternions in its shared
    frame (FineART, RealSource), mapped into the unified frame with `ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D`."""

    def project(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        positions, quaternions = gripper_pose(joints[None], side)
        return _mapped_grasp_pose(
            state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D, side, positions[0], quaternions[0]
        )

    return project


def _robomind_franka_projection(side: Side) -> GraspPoseProjection:
    def project(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        projected = robomind2_lerobot_dataset.project_to_unified_16d(
            _bimanual_vector(side, np.concatenate([joints, [0.0]])), "franka"
        )
        block = projected[:8] if side == "left" else projected[8:]
        return _mapped_grasp_pose(
            state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D, side, block[:3], block[3:7]
        )

    return project


def _rotation_error_deg(first: at.Float[np.ndarray, "3 3"], second: at.Float[np.ndarray, "3 3"]) -> float:
    """The angle of the rotation between two rotation matrices."""
    return float(np.degrees(np.arccos(np.clip((np.trace(first.T @ second) - 1) / 2, -1.0, 1.0))))


def _arm_placement(arm_spec: str, project: GraspPoseProjection) -> ArmPlacement:
    """The base transform that puts `arm_spec`'s grasp pose onto `project`'s at the arm's home joints, checked at a
    second set of joints.

    Raises ValueError when the arm model and the projection disagree there, which means they are not the same chain.
    """
    arm = arm_model(arm_spec)
    model_position, model_axes = arm.grasp_pose(arm.home)
    unified_position, unified_axes = project(arm.home)
    rotation = unified_axes @ model_axes.T
    base = robot_models.base_transform(unified_position - rotation @ model_position, rotation)
    check_joints = np.clip(arm.home + _CHECK_JOINT_OFFSET, arm.lower, arm.upper)
    model_position, model_axes = arm.grasp_pose(check_joints)
    unified_position, unified_axes = project(check_joints)
    position_error = float(np.linalg.norm(rotation @ model_position + base[:3, 3] - unified_position))
    rotation_error = _rotation_error_deg(rotation @ model_axes, unified_axes)
    if position_error > _MAX_PLACEMENT_POSITION_ERROR_M or rotation_error > _MAX_PLACEMENT_ROTATION_ERROR_DEG:
        raise ValueError(
            f"{arm_spec} on its derived base misses the dataset's grasp pose by {position_error * 1e3:.3f} mm and "
            f"{rotation_error:.4f} degrees: the arm model and the dataset's projection are not the same chain"
        )
    return ArmPlacement(arm_spec, base)


@dataclasses.dataclass(frozen=True)
class _RigDescription:
    """A rig before its arms are placed: per side the arm spec and the dataset's projection of that arm's joints."""

    robot: str
    arms: Mapping[Side, tuple[str, GraspPoseProjection]]
    estimated_placement: bool = False
    schematic: bool = False


def _yam_arm_spec(calibration: yam_kinematics.YamEefCalibration) -> str:
    """`yam_linear` or `yam_crank`, whichever gripper's grasp point the calibration tracks."""
    for gripper_type, grasp_point in yam_kinematics.YAM_GRASP_POINT_IN_FLANGE.items():
        if np.allclose(calibration.grasp_point_in_flange, grasp_point):
            return f"yam_{gripper_type}"
    raise ValueError(f"no YAM gripper has the grasp point {calibration.grasp_point_in_flange}")


def _describe_rig(
    dataset_kind: str,
    source_name: str,
    *,
    yam_calibration: yam_kinematics.YamEefCalibration | None = None,
    waist_pitch_lift: at.Float[np.ndarray, " 2"] | None = None,
) -> _RigDescription:
    """`robot_rig`'s arm specs and projections, validated, before the arms are placed."""
    if dataset_kind != "agibot_beta" and waist_pitch_lift is not None:
        raise ValueError("waist_pitch_lift only places AgiBot Beta's arms")
    if dataset_kind not in YAM_DATASET_KINDS and yam_calibration is not None:
        raise ValueError("yam_calibration only places YAM arms")
    if dataset_kind == "robocoin":
        return _RigDescription(
            "AgileX (PiPER arms)", {side: ("agilex_piper", _agilex_projection(side)) for side in SIDES}
        )
    if dataset_kind in ("agibot_world", "agibot_world_2026"):
        return _RigDescription(
            "AgiBot G2", {side: (f"agibot_g2_{side}", _agibot_g2_projection(side)) for side in SIDES}
        )
    if dataset_kind == "agibot_beta":
        if waist_pitch_lift is None:
            raise ValueError("AgiBot Beta's arms need the frame's waist pitch and lift")
        waist = np.asarray(waist_pitch_lift, dtype=np.float64)
        if waist.shape != (2,):
            raise ValueError(f"waist_pitch_lift must hold [pitch, lift], got shape {waist.shape}")
        return _RigDescription(
            "AgiBot G1",
            {side: (f"agibot_g1_{side}", _agibot_g1_projection(side, waist)) for side in SIDES},
            schematic=True,
        )
    if dataset_kind in YAM_DATASET_KINDS:
        if dataset_kind == "abc_130k" and yam_calibration is None:
            raise ValueError("ABC's arms need the episode's calibration (right-arm mount and gripper)")
        calibration = yam_kinematics.DEFAULT_EEF_CALIBRATION if yam_calibration is None else yam_calibration
        return _RigDescription(
            "I2RT YAM", {side: (_yam_arm_spec(calibration), _yam_projection(side, calibration)) for side in SIDES}
        )
    if dataset_kind == "robomind2":
        setup = robomind2_lerobot_dataset.setup_of(source_name.rsplit("/", 1)[-1])
        if setup == "franka":
            return _RigDescription(
                "Franka Panda",
                {side: ("robomind_franka", _robomind_franka_projection(side)) for side in SIDES},
                estimated_placement=True,
            )
        robot = "AgileX (PiPER arms)" if setup == "agilex" else "AgileX mobile (PiPER arms)"
        return _RigDescription(robot, {side: ("agilex_piper", _agilex_projection(side)) for side in SIDES})
    if dataset_kind == "realsource":
        return _RigDescription(
            "Realman RS-02",
            {
                side: (
                    f"realsource_rm75_{side}",
                    _shared_frame_projection(side, realsource_lerobot_dataset.gripper_pose),
                )
                for side in SIDES
            },
            estimated_placement=True,
        )
    if dataset_kind == "fineart":
        return _RigDescription(
            "Trossen Stationary AI (WidowX AI arms)",
            {
                side: ("trossen_wxai", _shared_frame_projection(side, fineart_lerobot_dataset.gripper_pose))
                for side in SIDES
            },
            estimated_placement=True,
        )
    raise ValueError(f"unknown dataset kind {dataset_kind!r}; expected one of {DATASET_KINDS}")


def robot_rig(
    dataset_kind: str,
    source_name: str,
    *,
    yam_calibration: yam_kinematics.YamEefCalibration | None = None,
    waist_pitch_lift: at.Float[np.ndarray, " 2"] | None = None,
) -> RobotRig:
    """The robot that draws `source_name`'s unified poses (a LeRobot source of `dataset_kind`, one of `DATASET_KINDS`).

    `yam_calibration` is required for ABC, whose stations differ per episode in the right arm's mount (0.61 or 0.80 m
    from the left) and in the gripper (linear or crank): pass the calibration the loader projected the episode with
    (`MolmoYamLeRobotDataset.eef_calibration`). MolmoYAM and WorldEngine use `yam_kinematics.DEFAULT_EEF_CALIBRATION`
    unless one is passed. `waist_pitch_lift` is required for AgiBot Beta: the measured torso pitch (rad) and lift (m)
    (`observation.states.waist.position`) at the frame drawn, since the G1's arms ride on its torso and Beta's poses
    are recorded in the frame below it. The mix's camera-motion filter (`AgiBotBetaCameraMotionFilter`) admits only
    windows whose waist stays within its `waist_position_range_threshold`, so one value holds for a whole sample.
    """
    description = _describe_rig(
        dataset_kind, source_name, yam_calibration=yam_calibration, waist_pitch_lift=waist_pitch_lift
    )
    return RobotRig(
        robot=description.robot,
        arms={side: _arm_placement(arm_spec, project) for side, (arm_spec, project) in description.arms.items()},
        estimated_placement=description.estimated_placement,
        schematic=description.schematic,
    )


# =============================================================================
# A training sample's state and action chunk on the robot
# =============================================================================

# Colors of the action chunk's translucent arms and grasp points, per side.
_SIDE_COLORS: Mapping[Side, str] = {"left": "#2a78d6", "right": "#eb6834"}


def _state_poses(
    state: at.Float[np.ndarray, " 16"],
) -> dict[Side, tuple[at.Float[np.ndarray, " 3"], at.Float[np.ndarray, "3 3"], float]]:
    """Each arm's grasp point, gripper axes and opening of a unified 16D state (`UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC`:
    positions, xyzw quaternions whose matrix columns are the gripper's approach, jaw and up axes, then grippers in
    [0, 1] with 1 open)."""
    if state.shape != (16,):
        raise ValueError(f"expected a unified 16D state, got shape {state.shape}")
    return {
        side: (
            state[3 * index : 3 * index + 3],
            Rotation.from_quat(state[6 + 4 * index : 10 + 4 * index]).as_matrix(),
            float(state[14 + index]),
        )
        for index, side in enumerate(SIDES)
    }


def _action_poses(
    actions: at.Float[np.ndarray, "steps 20"],
) -> dict[
    Side, tuple[at.Float[np.ndarray, "steps 3"], at.Float[np.ndarray, "steps 3 3"], at.Float[np.ndarray, " steps"]]
]:
    """Each arm's grasp points, gripper axes and openings of a unified 20D action chunk
    (`UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC`: positions, 6D rotations of the gripper axes, then grippers)."""
    if actions.ndim != 2 or actions.shape[1] != 20:
        raise ValueError(f"expected [T, 20] unified actions, got shape {actions.shape}")
    return {
        side: (
            actions[:, 3 * index : 3 * index + 3],
            robot_models.axes_from_rot6d(actions[:, 6 + 6 * index : 12 + 6 * index]),
            actions[:, 18 + index],
        )
        for index, side in enumerate(SIDES)
    }


def _in_base_frame(
    base_transform: at.Float[np.ndarray, "4 4"],
    positions: at.Float[np.ndarray, "steps 3"],
    axes: at.Float[np.ndarray, "steps 3 3"],
) -> tuple[at.Float[np.ndarray, "steps 3"], at.Float[np.ndarray, "steps 3 3"]]:
    """Points and axes of the unified frame, expressed in the frame of an arm's base (placed by `base_transform`)."""
    rotation, translation = base_transform[:3, :3], base_transform[:3, 3]
    return (positions - translation) @ rotation, rotation.T @ axes


@functools.cache
def _mesh_set(arm_spec: str) -> list[robot_models.VisualMesh]:
    return arm_model(arm_spec).visual_meshes()


def sample_scene_page(
    rig: RobotRig,
    state: at.Float[np.ndarray, " 16"],
    actions: at.Float[np.ndarray, "steps 20"],
    action_fps: float,
    frames: list[at.UInt8[np.ndarray, "height width 3"]],
    frame_times: at.Float[np.ndarray, " frames"],
    caption: str,
) -> tuple[str, list[dict[str, str | float]]]:
    """A `robot_scene_page` of one training sample: the robot at the sample's state, solid, and the action chunk the
    sample trains on, as translucent arms stepping through it and every chunk target's grasp point as a dot.

    `state` and `actions` are the loader's unified state and action chunk (before chunk deltas), step `k` of the chunk
    drawn at `k / action_fps` seconds; `frames` are the sample's RGB camera images at `frame_times` seconds on the
    same clock. Each arm is posed by IK in its base frame: the state from scratch, then the chunk step by step
    from the state's joints, so a redundant arm keeps one elbow. Returns the page and, per arm, the largest IK
    residuals over the action chunk, which grow when a target lies outside the arm model's reach.
    """
    num_steps = len(actions)
    step_times = np.arange(num_steps) / action_fps
    state_poses = _state_poses(np.asarray(state, np.float64))
    chunk_poses = _action_poses(np.asarray(actions, np.float64))
    actors, points, ik_residual_rows = [], [], []
    for side in SIDES:
        placement = rig.arms[side]
        arm = arm_model(placement.arm_spec)
        position, axes, opening = state_poses[side]
        state_position_in_base, state_axes_in_base = _in_base_frame(
            placement.base_transform, position[None], axes[None]
        )
        state_joints = arm.solve_ik(state_position_in_base, state_axes_in_base).joints
        chunk_positions, chunk_axes, chunk_openings = chunk_poses[side]
        chunk_positions_in_base, chunk_axes_in_base = _in_base_frame(
            placement.base_transform, chunk_positions, chunk_axes
        )
        chunk = arm.solve_ik(chunk_positions_in_base, chunk_axes_in_base, seed=state_joints[0])
        actors.append(
            robot_scene_page.SceneActor(
                f"{side} arm at this frame",
                placement.arm_spec,
                np.repeat(
                    arm.track(state_joints, np.clip([opening], 0.0, 1.0), placement.base_transform), num_steps, axis=0
                ),
            )
        )
        actors.append(
            robot_scene_page.SceneActor(
                f"{side} arm through the action chunk",
                placement.arm_spec,
                arm.track(chunk.joints, np.clip(chunk_openings, 0.0, 1.0), placement.base_transform),
                opacity=0.45,
                color=_SIDE_COLORS[side],
            )
        )
        points.append(
            robot_scene_page.PointTrack(
                f"{side} chunk grasp points",
                np.repeat(chunk_positions[None], num_steps, axis=0),
                _SIDE_COLORS[side],
                size=3.0,
            )
        )
        ik_residual_rows.append(
            {
                "arm": side,
                "largest IK miss (mm)": round(1000 * float(chunk.position_residuals.max()), 2),
                "largest IK turn (deg)": round(float(chunk.rotation_residuals_deg.max()), 2),
            }
        )
    clip = robot_scene_page.SceneClip(
        label="training sample",
        step_times=step_times,
        actors=actors,
        frames=frames,
        frame_times=np.asarray(frame_times, np.float64),
        points=points,
        caption=caption,
        table=ik_residual_rows,
    )
    notes = [rig.robot]
    if rig.estimated_placement:
        notes.append("arm placement is an estimate the data does not confirm")
    if rig.schematic:
        notes.append("drawn schematically: its maker publishes no meshes")
    page = robot_scene_page.build_page(
        [clip],
        {placement.arm_spec: _mesh_set(placement.arm_spec) for placement in rig.arms.values()},
        legend=" · ".join(notes),
        floor_height=None,
    )
    return page, ik_residual_rows
