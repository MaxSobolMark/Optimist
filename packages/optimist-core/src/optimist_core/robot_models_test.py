import dataclasses
import hashlib
import itertools
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optimist_core.agibot_g1_kinematics as agibot_g1_kinematics
import optimist_core.agibot_g2_kinematics as agibot_g2_kinematics
import optimist_core.agilex_aloha_kinematics as agilex_aloha_kinematics
import optimist_core.robot_models as robot_models
import optimist_core.yam_kinematics as yam_kinematics
import optimist_data.droid_lerobot_dataset as droid_lerobot_dataset
import optimist_data.openneodata_single_lerobot_dataset as openneodata_single_lerobot_dataset

# A six-joint arm with a two-finger slide gripper. Visual meshes are in group 2 and a collision box in group 3, as in
# MuJoCo Menagerie. The flange is `link6`; the grasp point sits 0.1 m beyond it along its +z.
_ARM_MJCF = """
<mujoco>
  <asset>
    <mesh name="link" vertex="-0.02 -0.02 0  0.02 -0.02 0  0.02 0.02 0  -0.02 0.02 0
                               -0.02 -0.02 0.1  0.02 -0.02 0.1  0.02 0.02 0.1  -0.02 0.02 0.1"/>
    <mesh name="finger" vertex="-0.005 -0.005 0  0.005 -0.005 0  0.005 0.005 0  -0.005 0.005 0
                                 -0.005 -0.005 0.05  0.005 -0.005 0.05  0.005 0.005 0.05  -0.005 0.005 0.05"/>
  </asset>
  <worldbody>
    <body name="base" pos="0.3 0.2 0.5" quat="0.7071068 0 0 0.7071068">
      <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
      <geom type="box" size="0.05 0.05 0.05" group="3"/>
      <body name="link1" pos="0 0 0.1"><joint name="joint1" axis="0 0 1" range="-3 3"/>
        <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
        <body name="link2" pos="0 0 0.1"><joint name="joint2" axis="0 1 0" range="-2 2"/>
          <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
          <body name="link3" pos="0 0 0.1"><joint name="joint3" axis="0 1 0" range="-2.5 2.5"/>
            <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
            <body name="link4" pos="0 0 0.1"><joint name="joint4" axis="0 0 1" range="-3 3"/>
              <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
              <body name="link5" pos="0 0 0.1"><joint name="joint5" axis="0 1 0" range="-2 2"/>
                <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
                <body name="link6" pos="0 0 0.1"><joint name="joint6" axis="0 0 1" range="-3 3"/>
                  <geom type="mesh" mesh="link" group="2" contype="0" conaffinity="0"/>
                  <body name="left_finger" pos="0 0.01 0.0"><joint name="left_slide" type="slide" axis="0 1 0"
                      range="0 0.04"/>
                    <geom type="mesh" mesh="finger" group="2" contype="0" conaffinity="0"/>
                  </body>
                  <body name="right_finger" pos="0 -0.01 0.0"><joint name="right_slide" type="slide" axis="0 -1 0"
                      range="0 0.04"/>
                    <geom type="mesh" mesh="finger" group="2" contype="0" conaffinity="0"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_GRASP_POINT_IN_FLANGE = (0.0, 0.0, 0.1)
# Columns: approach along the flange's +z, jaw along +y (the fingers' opening axis), up = approach x jaw = -x.
_AXES_IN_FLANGE = ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))


def _spec(model_path: pathlib.Path, *, stretched_finger_bodies: tuple[str, ...] = ()) -> robot_models.ArmSpec:
    return robot_models.ArmSpec(
        name="test_arm",
        model_path=str(model_path),
        root_body="base",
        arm_joints=tuple(f"joint{index}" for index in range(1, 7)),
        gripper_joints=(
            robot_models.GripperJoint("left_slide", closed=0.0, open=0.04),
            robot_models.GripperJoint("right_slide", closed=0.0, open=0.04),
        ),
        visual_geom_groups=(2,),
        home_joints=(0.0, 0.3, 0.6, 0.0, 0.5, 0.0),
        grasp_frame=robot_models.GraspFrame(
            flange_body="link6",
            point_in_flange=_GRASP_POINT_IN_FLANGE,
            axes_in_flange=_AXES_IN_FLANGE,
            stretched_finger_bodies=stretched_finger_bodies,
        ),
    )


@pytest.fixture
def arm(tmp_path) -> robot_models.ArmModel:
    model_path = tmp_path / "arm.xml"
    model_path.write_text(_ARM_MJCF)
    return robot_models.ArmModel(_spec(model_path))


def test_root_body_is_moved_to_the_origin(arm):
    arm.geom_transforms(np.zeros(6))
    root = arm.model.body("base").id
    np.testing.assert_allclose(arm.data.xpos[root], 0.0, atol=1e-9)
    np.testing.assert_allclose(arm.data.xmat[root].reshape(3, 3), np.eye(3), atol=1e-9)


def test_grasp_pose_at_zero_joints(arm):
    position, axes = arm.grasp_pose(np.zeros(6))
    np.testing.assert_allclose(position, (0.0, 0.0, 0.7), atol=1e-9)
    np.testing.assert_allclose(axes, np.array(_AXES_IN_FLANGE), atol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_ik_reaches_poses_from_forward_kinematics(arm, seed):
    rng = np.random.default_rng(seed)
    target_joints = rng.uniform(arm.lower * 0.6, arm.upper * 0.6)
    position, axes = arm.grasp_pose(target_joints)
    solution = arm.solve_ik(position[None], axes[None])
    assert solution.position_residuals[0] < 1e-3
    assert solution.rotation_residuals_deg[0] < 0.5
    reached_position, reached_axes = arm.grasp_pose(solution.joints[0])
    np.testing.assert_allclose(reached_position, position, atol=1e-3)
    np.testing.assert_allclose(reached_axes, axes, atol=1e-2)


def test_ik_follows_a_trajectory_from_per_step_seeds(arm):
    rng = np.random.default_rng(0)
    start = rng.uniform(arm.lower * 0.5, arm.upper * 0.5)
    trajectory = start + np.linspace(0.0, 0.3, 8)[:, None]
    poses = [arm.grasp_pose(joints) for joints in trajectory]
    positions = np.array([pose[0] for pose in poses])
    axes = np.array([pose[1] for pose in poses])
    solution = arm.solve_ik(positions, axes, per_step_seeds=trajectory)
    assert solution.joints.shape == (8, 6)
    assert solution.position_residuals.max() < 1e-4
    np.testing.assert_allclose(solution.joints, trajectory, atol=1e-2)


def test_track_places_the_arm_with_the_base_transform(arm):
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    base = robot_models.base_transform((1.0, 2.0, 3.0), rotation)
    joints = np.array([np.zeros(6), np.full(6, 0.2)])
    track = arm.track(joints, np.array([1.0, 0.0]), base)
    assert track.shape == (2, len(arm.visual_geoms), 3, 4)
    for step in range(2):
        local = arm.geom_transforms(joints[step], gripper_open=(1.0, 0.0)[step])
        np.testing.assert_allclose(track[step, :, :, :3], rotation @ local[:, :, :3], atol=1e-9)
        np.testing.assert_allclose(track[step, :, :, 3], local[:, :, 3] @ rotation.T + (1.0, 2.0, 3.0), atol=1e-9)


def test_track_rejects_mismatched_lengths(arm):
    with pytest.raises(ValueError, match="gripper"):
        arm.track(np.zeros((3, 6)), np.ones(2), np.eye(4))


def test_gripper_opening_moves_the_fingers(arm):
    left_finger = arm.visual_geoms.index(
        next(geom for geom in arm.visual_geoms if arm.model.body(arm.model.geom_bodyid[geom]).name == "left_finger")
    )
    closed = arm.geom_transforms(np.zeros(6), gripper_open=0.0)[left_finger, :, 3]
    half_open = arm.geom_transforms(np.zeros(6), gripper_open=0.5)[left_finger, :, 3]
    np.testing.assert_allclose(half_open - closed, (0.0, 0.02, 0.0), atol=1e-9)


def test_visual_meshes_skip_collision_groups(arm):
    meshes = arm.visual_meshes(decimation_cell_m=None)
    assert len(meshes) == len(arm.visual_geoms) == 9
    assert all(mesh.faces.max() < len(mesh.vertices) for mesh in meshes)


def test_arm_without_a_grasp_frame_draws_but_cannot_solve_ik(tmp_path):
    model_path = tmp_path / "arm.xml"
    model_path.write_text(_ARM_MJCF)
    arm = robot_models.ArmModel(dataclasses.replace(_spec(model_path), grasp_frame=None))
    assert arm.track(np.zeros((1, 6)), np.ones(1), np.eye(4)).shape[0] == 1
    with pytest.raises(ValueError, match="grasp frame"):
        arm.solve_ik(np.zeros((1, 3)), np.eye(3)[None])


def test_stretched_fingers_reach_the_grasp_point(tmp_path):
    model_path = tmp_path / "arm.xml"
    model_path.write_text(_ARM_MJCF)
    arm = robot_models.ArmModel(_spec(model_path, stretched_finger_bodies=("left_finger", "right_finger")))
    meshes = arm.visual_meshes(decimation_cell_m=None)
    rest = arm.geom_transforms(arm.home)
    grasp_point, axes = arm.grasp_pose(arm.home)
    approach = axes[:, 0]
    for index, geom in enumerate(arm.visual_geoms):
        if arm.model.body(arm.model.geom_bodyid[geom]).name in ("left_finger", "right_finger"):
            base_vertices = meshes[index].vertices @ rest[index, :, :3].T + rest[index, :, 3]
            assert np.isclose((base_vertices @ approach).max(), grasp_point @ approach, atol=1e-6)


def test_decimation_merges_close_vertices():
    vertices = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 2, 3], [1, 2, 3], [0, 1, 2]])
    merged_vertices, merged_faces = robot_models.decimate(vertices, faces, 0.01)
    assert len(merged_vertices) == 3
    assert merged_faces.shape == (1, 3)


def test_axes_from_rot6d_are_orthonormal():
    rot6d = np.array([2.0, 0.0, 0.0, 0.3, 1.0, 0.0])
    axes = robot_models.axes_from_rot6d(rot6d)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(axes[:, 0], (1.0, 0.0, 0.0))


@pytest.mark.manual
@pytest.mark.parametrize(
    "name", sorted(name for name, spec in robot_models.ARM_SPECS.items() if spec.grasp_frame is not None)
)
def test_registered_arms_reach_their_own_poses(name):
    """Fetches the arm's model at its pinned revision."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS[name])
    rng = np.random.default_rng(0)
    for _ in range(3):
        target_joints = arm.home + rng.uniform(-0.3, 0.3, arm.num_arm_joints)
        position, axes = arm.grasp_pose(target_joints)
        solution = arm.solve_ik(position[None], axes[None], seed=arm.home)
        assert solution.position_residuals[0] < 1e-3
        assert solution.rotation_residuals_deg[0] < 0.5


def _agilex_urdf_link(name: str) -> str:
    return (
        f'<link name="{name}"><visual><geometry><mesh filename="package://aloha_new_description/meshes/{name}.dae"/>'
        f'</geometry></visual><collision><geometry><mesh filename="package://aloha_new_description/meshes/{name}.STL"/>'
        "</geometry></collision></link>"
    )


def test_one_agilex_arm_urdf_keeps_one_arm_with_stl_visuals():
    links = ["footprint", "fl_base_link", *(f"fl_link{index}" for index in range(1, 9)), "fr_base_link"]
    joints = [("footprint", "fl_base_link"), ("fl_base_link", "fl_link1"), ("footprint", "fr_base_link")]
    robot_urdf = (
        '<robot name="aloha">'
        + "".join(_agilex_urdf_link(name) for name in links)
        + "".join(
            f'<joint name="{parent}_to_{child}" type="fixed"><parent link="{parent}"/><child link="{child}"/></joint>'
            for parent, child in joints
        )
        + "</robot>"
    )

    arm = ET.fromstring(robot_models.one_agilex_arm_urdf(robot_urdf, pathlib.Path("/meshes")))

    assert [link.get("name") for link in arm.findall("link")] == links[1:-1]
    assert [joint.get("name") for joint in arm.findall("joint")] == ["fl_base_link_to_fl_link1"]
    assert not arm.findall(".//collision")
    assert {mesh.get("filename") for mesh in arm.iter("mesh")} == {f"/meshes/{name}.STL" for name in links[1:-1]}


def test_one_agilex_arm_urdf_rejects_a_description_without_the_arm():
    with pytest.raises(ValueError, match="lacks"):
        robot_models.one_agilex_arm_urdf('<robot name="aloha"></robot>', pathlib.Path("/meshes"))


@pytest.mark.manual
def test_agilex_arm_matches_its_analytic_kinematics():
    """Fetches AgileX's robot description at the pinned commit."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS["agilex_piper"])
    joints = np.random.default_rng(0).uniform(arm.lower, arm.upper, size=(5, arm.num_arm_joints))
    position, axes = zip(*(arm.grasp_pose(row) for row in joints), strict=True)
    expected_position, expected_quaternion = agilex_aloha_kinematics.gripper_pose(joints, "left")
    mount = np.array(agilex_aloha_kinematics._MOUNT_XYZ["left"])
    np.testing.assert_allclose(np.array(position), expected_position - mount, atol=1e-6)
    np.testing.assert_allclose(np.array(axes), Rotation.from_quat(expected_quaternion).as_matrix(), atol=1e-6)


@pytest.mark.manual
def test_agilex_joint_limits_match_the_robot_description():
    """Fetches AgileX's robot description at the pinned commit."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS["agilex_piper"])

    np.testing.assert_allclose(arm.lower, agilex_aloha_kinematics.ARM_JOINT_LOWER_LIMITS, atol=1e-3)
    np.testing.assert_allclose(arm.upper, agilex_aloha_kinematics.ARM_JOINT_UPPER_LIMITS, atol=1e-3)


def _rs02_link(name: str) -> str:
    return (
        f'<link name="{name}"><visual><origin xyz="0 0 0" rpy="0 0 3.14"/><geometry>'
        f'<mesh filename="package://RS-02/meshes/{name}.STL"/></geometry></visual><collision><geometry>'
        f'<mesh filename="package://RS-02/meshes/{name}.STL"/></geometry></collision></link>'
    )


def test_one_rs02_arm_urdf_draws_the_arm_with_rm75_meshes_and_only_the_pads_of_the_gripper():
    arm_links = ["l_base_link", *(f"L_Link_{index}" for index in range(1, 8)), "ltool_base_link"]
    finger_links = [
        f"ltool_{finger}_{part}_Link" for finger in ("Left", "Right") for part in ("1", "2", "Support", "Pad")
    ]
    chain = [*arm_links, *finger_links]
    robot_urdf = (
        '<robot name="RS-02">'
        + "".join(_rs02_link(name) for name in ["base_link", *chain, "r_base_link"])
        + "".join(
            f'<joint name="j{index}" type="fixed"><parent link="{parent}"/><child link="{child}"/></joint>'
            for index, (parent, child) in enumerate(zip(["base_link", *chain[:-1]], chain, strict=True))
        )
        + "</robot>"
    )

    arm = ET.fromstring(robot_models.one_rs02_arm_urdf(robot_urdf, "l", pathlib.Path("/rm75"), pathlib.Path("/pads")))

    assert sorted(link.get("name") for link in arm.findall("link")) == sorted(chain)
    assert "j0" not in {joint.get("name") for joint in arm.findall("joint")}
    assert not arm.findall(".//collision")
    meshes = {link.get("name"): link.find("visual/geometry/mesh") for link in arm.findall("link")}
    assert meshes["l_base_link"].get("filename") == "/rm75/base_link.STL"
    assert meshes["L_Link_3"].get("filename") == "/rm75/link_3.STL"
    assert arm.find("link[@name='L_Link_3']/visual/origin").get("rpy") == "0 0 0"
    assert meshes["ltool_Left_Pad_Link"].get("filename") == "/pads/ltool_Left_Pad_Link.STL"
    assert meshes["ltool_Left_1_Link"] is None


def test_one_rs02_arm_urdf_rejects_an_unknown_side():
    with pytest.raises(ValueError, match="side"):
        robot_models.one_rs02_arm_urdf("<robot/>", "x", pathlib.Path("/rm75"), pathlib.Path("/pads"))


def test_wxai_follower_drops_only_the_mesh_default():
    model_xml = '<mujoco><default><mesh maxhullvert="64"/><default class="visual"/></default></mujoco>'
    assert robot_models.wxai_follower_without_mesh_default(model_xml) == (
        '<mujoco><default><default class="visual"/></default></mujoco>'
    )


def test_wxai_follower_refuses_a_model_without_the_mesh_default():
    with pytest.raises(ValueError, match="exactly one"):
        robot_models.wxai_follower_without_mesh_default("<mujoco><default/></mujoco>")


def test_yam_with_joint_ranges_replaces_only_the_arm_joint_ranges():
    model_xml = (
        "<mujoco><worldbody><body>"
        + "".join(f'<joint name="joint{index}" range="-1 1"/>' for index in range(1, 7))
        + '<joint name="left_finger" range="0 0.03"/></body></worldbody></mujoco>'
    )
    ranges = np.array([(-float(index), float(index) + 0.5) for index in range(1, 7)])

    joints = {
        joint.get("name"): joint.get("range")
        for joint in ET.fromstring(robot_models.yam_with_joint_ranges(model_xml, ranges)).iter("joint")
    }

    assert joints["joint1"] == "-1 1.5"
    assert joints["joint6"] == "-6 6.5"
    assert joints["left_finger"] == "0 0.03"


def test_yam_with_joint_ranges_rejects_missing_arm_joints_or_misshapen_ranges():
    with pytest.raises(ValueError, match="lacks joints"):
        robot_models.yam_with_joint_ranges("<mujoco/>", np.zeros((6, 2)))
    with pytest.raises(ValueError, match="joint ranges"):
        robot_models.yam_with_joint_ranges("<mujoco/>", np.zeros((5, 2)))


def _g2_description(side: str) -> str:
    links = [*robot_models._g2_arm_links(side), "body_link5", f"arm_{'r' if side == 'l' else 'l'}_link1"]
    chain = list(robot_models._g2_arm_links(side))
    return (
        '<robot name="G2">'
        + "".join(
            f'<link name="{name}"><visual><geometry><mesh filename="package://x/{name}.fbx"/></geometry></visual>'
            f'<collision><geometry><mesh filename="package://x/{name}.STL"/></geometry></collision></link>'
            for name in links
        )
        + "".join(
            f'<joint name="j{index}" type="fixed"><parent link="{parent}"/><child link="{child}"/></joint>'
            for index, (parent, child) in enumerate(itertools.pairwise(chain))
        )
        + '<joint name="body" type="fixed"><parent link="body_link5"/><child link="arm_base_link"/></joint>'
        + "</robot>"
    )


def test_one_g2_arm_urdf_keeps_one_arm_with_the_ros_package_meshes():
    arm = ET.fromstring(robot_models.one_g2_arm_urdf(_g2_description("l"), "l", pathlib.Path("/g2")))

    assert {link.get("name") for link in arm.findall("link")} == set(robot_models._g2_arm_links("l"))
    assert "body" not in {joint.get("name") for joint in arm.findall("joint")}
    assert not arm.findall(".//collision")
    meshes = {link.get("name"): link.find("visual/geometry/mesh") for link in arm.findall("link")}
    assert meshes["arm_l_link3"].get("filename") == "/g2/arm/crs/arm_link3.STL"
    assert meshes["gripper_l_inner_link2"].get("filename") == "/g2/gripper/omnipicker/convex/inner_link2.STL"
    assert meshes["arm_base_link"] is None


def test_one_g2_arm_urdf_rejects_an_unknown_side_or_a_description_without_the_arm():
    with pytest.raises(ValueError, match="side"):
        robot_models.one_g2_arm_urdf("<robot/>", "x", pathlib.Path("/g2"))
    with pytest.raises(ValueError, match="lacks"):
        robot_models.one_g2_arm_urdf("<robot/>", "l", pathlib.Path("/g2"))


def _g1_description(side: str) -> str:
    """A G1-like chain: seven revolute joints about z, each 0.1 m along its parent's z."""
    links = [f"arm_{side}_base_link", *(f"arm_{side}_link{index}" for index in range(1, 8))]
    return (
        '<robot name="G1">'
        + "".join(f'<link name="{name}"/>' for name in links)
        + "".join(
            f'<joint name="idx2{index + 1}_arm_{side}_joint{index + 1}" type="revolute">'
            f'<origin xyz="0 0 0.1" rpy="0 0 0"/><parent link="{parent}"/><child link="{child}"/>'
            '<axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>'
            for index, (parent, child) in enumerate(itertools.pairwise(links))
        )
        + "</robot>"
    )


def test_one_g1_arm_schematic_mjcf_keeps_the_description_joints_and_draws_a_gripper(tmp_path):
    model_path = tmp_path / "g1.xml"
    grasp_point_in_link7 = np.array(robot_models.ARM_SPECS["agibot_g1_left"].grasp_frame.point_in_flange)
    model_path.write_text(robot_models.one_g1_arm_schematic_mjcf(_g1_description("l"), "l", grasp_point_in_link7))
    spec = dataclasses.replace(
        robot_models.ARM_SPECS["agibot_g1_left"],
        model_path=str(model_path),
        arm_joints=tuple(f"idx2{index}_arm_l_joint{index}" for index in range(1, 8)),
    )
    arm = robot_models.ArmModel(spec)

    position, axes = arm.grasp_pose(np.zeros(7))
    np.testing.assert_allclose(position, (0.0, 0.0, 0.7 + grasp_point_in_link7[2]), atol=1e-9)
    np.testing.assert_allclose(axes, robot_models.ARM_SPECS["agibot_g1_left"].grasp_frame.axes_in_flange, atol=1e-9)
    np.testing.assert_allclose(arm.lower, -2.0)
    closed = arm.geom_transforms(np.zeros(7), 0.0)[-2:, :, 3]
    opened = arm.geom_transforms(np.zeros(7), 1.0)[-2:, :, 3]
    # The fingers slide apart along link7 x, the gripper's jaw axis.
    np.testing.assert_allclose(
        abs((opened[0] - opened[1])[0]) - abs((closed[0] - closed[1])[0]), 2 * robot_models.G1_FINGER_OPEN_TRAVEL
    )
    np.testing.assert_allclose((opened - closed)[:, 1:], 0.0, atol=1e-9)


def test_one_g1_arm_schematic_mjcf_rejects_an_unknown_side_an_off_axis_grasp_point_or_a_missing_joint():
    with pytest.raises(ValueError, match="grasp point"):
        robot_models.one_g1_arm_schematic_mjcf(_g1_description("l"), "l", np.array((0.01, 0, 0.1)))
    with pytest.raises(ValueError, match="lacks"):
        robot_models.one_g1_arm_schematic_mjcf("<robot/>", "l", np.array((0, 0, 0.1)))
    with pytest.raises(ValueError, match="side"):
        robot_models.one_g1_arm_schematic_mjcf(_g1_description("l"), "x", np.array((0, 0, 0.1)))


def test_genie_sim_file_checks_an_lfs_object_against_its_pointer(tmp_path, monkeypatch):
    content = b"solid mesh"
    pointer = tmp_path / "pointer"
    pointer.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:"
        + hashlib.sha256(content).hexdigest().encode()
        + b"\nsize 10\n"
    )
    served = tmp_path / "served"
    monkeypatch.setattr(
        robot_models._download, "maybe_download", lambda url: served if "media.githubusercontent" in url else pointer
    )

    served.write_bytes(content)
    assert robot_models.genie_sim_file("a.STL") == served
    served.write_bytes(b"an error page")
    with pytest.raises(ValueError, match="SHA-256"):
        robot_models.genie_sim_file("a.STL")


@pytest.mark.manual
@pytest.mark.parametrize("gripper_type", ["linear", "crank"])
def test_yam_arm_matches_yam_kinematics(gripper_type):
    """Fetches the YAM model from Menagerie at the pinned commit."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS[f"yam_{gripper_type}"])
    np.testing.assert_allclose(np.stack([arm.lower, arm.upper], axis=1), yam_kinematics.parse_joint_limits())
    np.testing.assert_allclose(robot_models.YAM_GRIPPER_AXES_IN_LINK6, yam_kinematics._YAM_GRIPPER_AXES_IN_FLANGE)
    calibration = yam_kinematics.YamEefCalibration(
        right_base_position=np.zeros(3), grasp_point_in_flange=yam_kinematics.YAM_GRASP_POINT_IN_FLANGE[gripper_type]
    )
    joints = np.random.default_rng(0).uniform(arm.lower, arm.upper, size=(20, 6))
    projected = yam_kinematics.joints_to_bimanual_eef(
        np.concatenate([joints, np.ones((20, 1)), np.zeros((20, 7))], axis=1),
        yam_kinematics.YamForwardKinematics(),
        calibration,
    )
    position, axes = zip(*(arm.grasp_pose(row) for row in joints), strict=True)
    np.testing.assert_allclose(np.array(position), projected[:, :3], atol=2e-5)
    np.testing.assert_allclose(np.array(axes), Rotation.from_quat(projected[:, 3:7]).as_matrix(), atol=1e-4)


@pytest.mark.manual
@pytest.mark.parametrize(("name", "side"), [("left", "left"), ("right", "right")])
def test_agibot_g2_arm_matches_its_kinematics(name, side):
    """Fetches the G2 description and meshes from genie_sim at the pinned commit."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS[f"agibot_g2_{name}"])
    joints = np.random.default_rng(0).uniform(np.maximum(arm.lower, -np.pi), np.minimum(arm.upper, np.pi), (20, 7))
    expected_position, expected_quaternion = agibot_g2_kinematics.forward_kinematics(joints, side)
    position, axes = zip(*(arm.grasp_pose(row) for row in joints), strict=True)
    np.testing.assert_allclose(np.array(position), expected_position, atol=1e-6)
    np.testing.assert_allclose(
        np.array(axes),
        Rotation.from_quat(expected_quaternion).as_matrix() @ agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK,
        atol=1e-6,
    )


@pytest.mark.manual
@pytest.mark.parametrize("side", ["l", "r"])
def test_agibot_g2_gripper_opens_along_the_jaw_axis_with_its_camera_on_the_up_side(side):
    """The description's Omnipicker sits a quarter turn off the real one; the spec turns it back."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS[f"agibot_g2_{'left' if side == 'l' else 'right'}"])
    _, axes = arm.grasp_pose(arm.home)
    end = arm.model.body(f"arm_{side}_end_link").id
    finger_ends = {}
    for opening in (0.0, 1.0):
        arm.geom_transforms(arm.home, opening)
        finger_ends[opening] = [
            arm.data.xpos[arm.model.body(f"gripper_{side}_{finger}_link2").id].copy() for finger in ("inner", "outer")
        ]
    gaps = {opening: (first - second) for opening, (first, second) in finger_ends.items()}
    assert abs(gaps[1.0] @ axes[:, 1]) > abs(gaps[0.0] @ axes[:, 1]) + 0.05
    assert abs(gaps[1.0] @ axes[:, 2]) < 0.01
    camera = [
        arm.data.geom_xpos[geom]
        for geom in arm.visual_geoms
        if arm.model.body(arm.model.geom_bodyid[geom]).name == f"gripper_{side}_camera_link"
    ]
    assert (camera[0] - arm.data.xpos[end]) @ axes[:, 2] > 0.03


@pytest.mark.manual
@pytest.mark.parametrize(("name", "side"), [("left", "left"), ("right", "right")])
def test_agibot_g1_arm_matches_its_kinematics_on_one_fixed_base(name, side):
    """Fetches the G1 description from genie_sim at the pinned commit. The kinematics run from the robot's base
    through the torso, so the arm model's mount must sit at one fixed pose for every arm configuration."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS[f"agibot_g1_{name}"])
    joints = np.random.default_rng(0).uniform(np.maximum(arm.lower, -np.pi), np.minimum(arm.upper, np.pi), (20, 7))
    other = np.zeros((20, 7))
    link7 = agibot_g1_kinematics.link7_poses(
        np.concatenate([joints, other] if side == "left" else [other, joints], axis=1), np.zeros((20, 2)), side
    )
    grasp_point = agibot_g1_kinematics.GRASP_POINT_IN_LINK7["120s"]
    bases = []
    for row, pose in zip(joints, link7, strict=True):
        position, axes = arm.grasp_pose(row)
        rotation = pose[:3, :3] @ agibot_g1_kinematics.GRIPPER_AXES_IN_LINK7 @ axes.T
        bases.append(
            np.concatenate([rotation, (pose[:3, 3] + pose[:3, :3] @ grasp_point - rotation @ position)[:, None]], 1)
        )
    np.testing.assert_allclose(np.array(bases), np.broadcast_to(bases[0], (20, 3, 4)), atol=1e-6)


def test_joint_limit_margin_widens_the_ik_ranges(tmp_path):
    model_path = tmp_path / "arm.xml"
    model_path.write_text(_ARM_MJCF)
    strict = robot_models.ArmModel(_spec(model_path))
    arm = robot_models.ArmModel(_spec(model_path), joint_limit_margin=0.05)
    np.testing.assert_allclose(arm.lower, strict.lower - 0.05)
    np.testing.assert_allclose(arm.upper, strict.upper + 0.05)
    with pytest.raises(ValueError, match="non-negative"):
        robot_models.ArmModel(_spec(model_path), joint_limit_margin=-0.1)


@pytest.mark.manual
@pytest.mark.parametrize(("name", "link7"), [("droid_panda", "link7"), ("droid_fr3", "fr3_link7")])
def test_droid_arm_grasp_pose_matches_the_loader_conversion_of_its_flange_pose(name, link7):
    """Fetches the arm's model from Menagerie at the pinned commit."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS[name])
    joints = np.array([0.3, -0.4, 0.2, -2.0, 0.1, 1.8, 0.5])
    arm._set_joints(joints)
    link7_id = arm.model.body(link7).id
    flange_rotation = arm.data.xmat[link7_id].reshape(3, 3).copy()
    flange_position = arm.data.xpos[link7_id] + flange_rotation @ robot_models._FRANKA_FLANGE_POSITION_IN_LINK7
    cartesian = np.concatenate([flange_position, Rotation.from_matrix(flange_rotation).as_euler("xyz")])

    converted = droid_lerobot_dataset.flange_poses_to_single_arm(cartesian[None], np.array([[0.0]]))[0]
    position, axes = arm.grasp_pose(joints)

    np.testing.assert_allclose(converted[:3], position, atol=1e-5)
    np.testing.assert_allclose(Rotation.from_quat(converted[3:7]).as_matrix(), axes, atol=1e-5)


@pytest.mark.manual
def test_openneodata_ur5e_grasp_pose_matches_the_loader_conversion_of_its_flange_pose():
    """Fetches the UR5e from Menagerie at the pinned commit. The UR5e records its flange, the model's
    `attachment_site`."""
    arm = robot_models.ArmModel(robot_models.ARM_SPECS["openneodata_ur5e"])
    joints = np.array([0.4, -1.2, 1.4, -1.8, -1.5, 0.3])
    arm._set_joints(joints)
    site = arm.model.site("attachment_site").id
    flange_rotation = arm.data.site_xmat[site].reshape(3, 3)
    eef_pose = np.concatenate([arm.data.site_xpos[site], flange_rotation[:, 0], flange_rotation[:, 1], [0.04]])

    converted = openneodata_single_lerobot_dataset.tool_poses_to_single_arm(eef_pose[None], "ur")[0]
    position, axes = arm.grasp_pose(joints)

    np.testing.assert_allclose(converted[:3], position, atol=1e-5)
    np.testing.assert_allclose(Rotation.from_quat(converted[3:7]).as_matrix(), axes, atol=1e-5)
