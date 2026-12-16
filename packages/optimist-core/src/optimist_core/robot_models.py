"""MuJoCo models of robot arms: forward and inverse kinematics of the unified gripper pose, and visual meshes.

An `ArmModel` wraps one arm's MuJoCo model. Posed from joint angles, it gives the grasp point and gripper axes of the
unified gripper convention (`unified_state_action_spaces`, "Gripper poses from robot models"), which is how the loaders
of datasets that record only joint angles compute their poses. It also finds the joint angles that reach such a pose,
and returns the arm's visual meshes and their transforms per pose, which `optimist.shared.robot_scene_page` draws.

Models come from MuJoCo Menagerie, or for robots Menagerie lacks from the maker's description, at pinned revisions.
They are fetched on first use into the optimist cache (Git repositories as sparse checkouts of only the directories
used), and the MuJoCo-readable variants derived from them are written next to their sources. `ARM_SPECS` registers
the arms we draw. An arm's `GraspFrame`, when it has one, has been checked against recorded data; an arm without one
can only be posed from its joint angles.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import errno
import functools
import hashlib
import pathlib
import subprocess
import time
import xml.etree.ElementTree as ET

import filelock
import huggingface_hub
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import optimist_core.agibot_g1_kinematics as _agibot_g1_kinematics
import optimist_core.agibot_g2_kinematics as _agibot_g2_kinematics
import optimist_core.agilex_aloha_kinematics as _agilex_kinematics
import optimist_core.array_typing as at
import optimist_core.download as _download
import optimist_core.unified_state_action_spaces as _unified_spaces
import optimist_core.yam_kinematics as _yam_kinematics

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "feadf76d42f8a2162426f7d226a3b539556b3bf5"
# AgileX's dual-arm robot description, the source of `agilex_aloha_kinematics`.
AGILEX_MOBILE_ALOHA_SIM_URL = "https://github.com/agilexrobotics/mobile_aloha_sim"
AGILEX_MOBILE_ALOHA_SIM_COMMIT = "f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a"
# Realman's RS-02, the robot of RealSource World. The dataset's (gated) repository holds the robot's URDF, whose arm
# joints reproduce the recorded end-effector poses, but of its meshes only the finger pads'. The arm links are drawn
# with the meshes of Realman's RM75-6FB-V, whose joints are the same (its link 7 sits 0.5 mm further out).
REALSOURCE_REPO_ID = "RealmanRobot/RealSource-World"
REALSOURCE_REVISION = "7b9a1667ba69032404f5299eba0837be68da16c7"
RM_MODELS_URL = "https://github.com/RealManRobot/rm_models"
RM_MODELS_COMMIT = "776c1a7dd668ba67bfb03636015c59c8ef6e1b43"
# Trossen's WidowX AI, the arm of FineART's Trossen Stationary AI. Menagerie added it after `MENAGERIE_COMMIT`.
TROSSEN_WXAI_MENAGERIE_COMMIT = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
# AgiBot's genie_sim, the source of `agibot_g1_kinematics` and `agibot_g2_kinematics`. Its meshes are Git LFS objects,
# so files are fetched by URL at the pinned commit rather than with a checkout.
GENIE_SIM_REPOSITORY = "AgibotTech/genie_sim"
GENIE_SIM_COMMIT = "24dc6bc4ae2accfa096ec02a4b8984c1ba8754bc"
_GENIE_SIM_G1_URDF = "source/data_collection/config/robot_cfg/G1/G1_omnipicker_fixed_dual.urdf"
_GENIE_SIM_G2_URDF = "source/data_collection/config/robot_cfg/G2/G2_omnipicker_fixed_dual.urdf"
# The G2 description's own visual meshes are not published; its ROS package holds the same arm (`crs`) and gripper.
_GENIE_SIM_G2_MESHES = "source/geniesim_ros/src/ros_ws/src/genie_sim_robot_model/robots/genie/g2/meshes"

# Attempts at the checkout lock when its NFS file handle goes stale.
_STALE_LOCK_MAX_ATTEMPTS = 8


def _git(*arguments: str) -> None:
    subprocess.run(["git", *arguments], check=True, capture_output=True, text=True)


def _pinned_checkout_path(url: str, commit: str, cache_name: str, relative_path: str) -> pathlib.Path:
    """Local path of `relative_path` in the repository at `url` and `commit`.

    The path's top-level directory is added to a sparse checkout under the optimist cache on first use.
    """
    top_directory = relative_path.split("/", 1)[0]
    checkout = _download.get_cache_dir() / cache_name / commit
    path = checkout / relative_path
    if path.is_file():
        return path
    # Releasing a lock unlinks its file before unlocking it, so on an NFS cache a host still waiting on the old file
    # gets ESTALE once the holder is done; it opens the lock again.
    for attempt in range(_STALE_LOCK_MAX_ATTEMPTS):
        try:
            with filelock.FileLock(str(checkout) + ".lock"):
                if not (checkout / ".git").exists():
                    checkout.parent.mkdir(parents=True, exist_ok=True)
                    _git("clone", "--filter=blob:none", "--no-checkout", "--sparse", url, str(checkout))
                    _git("-C", str(checkout), "checkout", commit)
                if not (checkout / top_directory).is_dir():
                    _git("-C", str(checkout), "sparse-checkout", "add", top_directory)
            break
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == _STALE_LOCK_MAX_ATTEMPTS - 1:
                raise
            time.sleep(1)
    if not path.is_file():
        raise FileNotFoundError(f"{relative_path} is not in {url} at {commit}")
    return path


def menagerie_path(relative_path: str) -> pathlib.Path:
    """Local path of `relative_path` (e.g. "ufactory_xarm7/xarm7.xml") in Menagerie at `MENAGERIE_COMMIT`."""
    return _pinned_checkout_path(MENAGERIE_URL, MENAGERIE_COMMIT, "mujoco_menagerie", relative_path)


_AGILEX_ARM_LINKS = ("fl_base_link", *(f"fl_link{index}" for index in range(1, 9)))


def one_agilex_arm_urdf(robot_urdf: str, meshes_directory: pathlib.Path) -> str:
    """The front-left arm of AgileX's robot description, from its mount (`fl_base_link`) to the fingers.

    MuJoCo reads the result: collision geometry is dropped, the visual meshes point at the STL copies of the
    description's Collada meshes (MuJoCo reads no Collada), and the compiler keeps the visuals, which MuJoCo otherwise
    discards from a URDF. Both arms of the robot are the same PiPER arm, so callers place this one for either side
    with a base transform.
    """
    source = ET.fromstring(robot_urdf)
    robot = ET.Element("robot", name="agilex_piper_arm")
    mujoco_element = ET.SubElement(robot, "mujoco")
    ET.SubElement(mujoco_element, "compiler", discardvisual="false", strippath="false", fusestatic="false")
    for link in source.findall("link"):
        if link.get("name") not in _AGILEX_ARM_LINKS:
            continue
        for collision in link.findall("collision"):
            link.remove(collision)
        for mesh in link.iter("mesh"):
            filename = mesh.get("filename")
            assert filename is not None
            relative = filename.removeprefix("package://aloha_new_description/meshes/")
            mesh.set("filename", str(meshes_directory / relative.replace(".dae", ".STL")))
        robot.append(link)
    for joint in source.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        assert parent is not None
        assert child is not None
        if parent.get("link") in _AGILEX_ARM_LINKS and child.get("link") in _AGILEX_ARM_LINKS:
            robot.append(joint)
    missing = set(_AGILEX_ARM_LINKS) - {link.get("name") for link in robot.findall("link")}
    if missing:
        raise ValueError(f"AgileX robot description lacks {sorted(missing)}")
    return ET.tostring(robot, encoding="unicode")


def agilex_piper_arm_model() -> pathlib.Path:
    """A MuJoCo-readable URDF of one PiPER arm of AgileX's robot (`one_agilex_arm_urdf`), cached next to its source."""
    robot_urdf = _pinned_checkout_path(
        AGILEX_MOBILE_ALOHA_SIM_URL,
        AGILEX_MOBILE_ALOHA_SIM_COMMIT,
        "agilex_mobile_aloha_sim",
        "aloha_new_description/urdf/aloha_new_v00.urdf",
    )
    arm_urdf = robot_urdf.with_name("optimist_one_piper_arm.urdf")
    with filelock.FileLock(str(arm_urdf) + ".lock"):
        if not arm_urdf.is_file():
            arm_urdf.write_text(one_agilex_arm_urdf(robot_urdf.read_text(), robot_urdf.parent.parent / "meshes"))
    return arm_urdf


RS02_SIDES: tuple[str, str] = ("l", "r")
_RS02_FINGER_LINKS = tuple(
    f"{finger}_{part}_Link" for finger in ("Left", "Right") for part in ("1", "2", "Support", "Pad")
)


def _rs02_arm_links(side: str) -> tuple[str, ...]:
    upper_side = side.upper()
    return (
        f"{side}_base_link",
        *(f"{upper_side}_Link_{index}" for index in range(1, 8)),
        f"{side}tool_base_link",
        *(f"{side}tool_{link}" for link in _RS02_FINGER_LINKS),
    )


def one_rs02_arm_urdf(
    robot_urdf: str, side: str, arm_meshes_directory: pathlib.Path, pad_meshes_directory: pathlib.Path
) -> str:
    """One arm of the RS-02 description (`side` "l" or "r"), from its mount (`{side}_base_link`) to the finger pads.

    MuJoCo reads the result: collision geometry is dropped, the mount and arm links are drawn with the RM75-6FB-V
    meshes in `arm_meshes_directory` (`base_link.STL`, `link_1.STL` ... `link_7.STL`, each in its link's frame), the
    finger pads with the RS-02 meshes in `pad_meshes_directory`, and the finger links the RealSource World repository
    has no mesh for are not drawn.
    """
    if side not in RS02_SIDES:
        raise ValueError(f"RS-02 side must be one of {RS02_SIDES}, got {side!r}")
    links = _rs02_arm_links(side)
    source = ET.fromstring(robot_urdf)
    robot = ET.Element("robot", name=f"rs02_{side}_arm")
    mujoco_element = ET.SubElement(robot, "mujoco")
    ET.SubElement(mujoco_element, "compiler", discardvisual="false", strippath="false", fusestatic="false")
    for link in source.findall("link"):
        name = link.get("name")
        if name not in links:
            continue
        for collision in link.findall("collision"):
            link.remove(collision)
        visual = link.find("visual")
        if visual is None:
            raise ValueError(f"RS-02 description: link {name} has no visual")
        mesh = visual.find("geometry/mesh")
        origin = visual.find("origin")
        if mesh is None or origin is None:
            raise ValueError(f"RS-02 description: link {name} has no visual mesh and origin")
        if name == links[0] or name.startswith(f"{side.upper()}_Link_"):
            mesh.set(
                "filename",
                str(arm_meshes_directory / ("base_link.STL" if name == links[0] else f"link_{name[-1]}.STL")),
            )
            origin.set("xyz", "0 0 0")
            origin.set("rpy", "0 0 0")
        elif name.endswith("_Pad_Link"):
            mesh.set("filename", str(pad_meshes_directory / f"{name}.STL"))
        else:
            link.remove(visual)
        robot.append(link)
    for joint in source.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        assert parent is not None
        assert child is not None
        if parent.get("link") in links and child.get("link") in links:
            robot.append(joint)
    missing = set(links) - {link.get("name") for link in robot.findall("link")}
    if missing:
        raise ValueError(f"RS-02 description lacks {sorted(missing)}")
    return ET.tostring(robot, encoding="unicode")


def _realsource_file(relative_path: str) -> pathlib.Path:
    """A file of the RealSource World repository at `REALSOURCE_REVISION`; the repository is gated, so the environment's
    Hugging Face token must belong to an account that accepted its license."""
    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            REALSOURCE_REPO_ID,
            relative_path,
            repo_type="dataset",
            revision=REALSOURCE_REVISION,
            cache_dir=_download.get_cache_dir() / "huggingface",
        )
    )


def rs02_arm_model(side: str) -> pathlib.Path:
    """A MuJoCo-readable URDF of one RS-02 arm (`one_rs02_arm_urdf`), cached next to the RM75 meshes."""
    robot_urdf = _realsource_file("RS-02/urdf/RS-02.urdf")
    pad_meshes = {_realsource_file(f"RS-02/meshes/{side}tool_{finger}_Pad_Link.STL") for finger in ("Left", "Right")}
    (pad_meshes_directory,) = {path.parent for path in pad_meshes}
    arm_meshes_directory = _pinned_checkout_path(
        RM_MODELS_URL, RM_MODELS_COMMIT, "rm_models", "RM75/urdf/RM75-6FB-V/meshes/base_link.STL"
    ).parent
    arm_urdf = arm_meshes_directory / f"optimist_rs02_{side}_arm.urdf"
    with filelock.FileLock(str(arm_urdf) + ".lock"):
        if not arm_urdf.is_file():
            arm_urdf.write_text(
                one_rs02_arm_urdf(robot_urdf.read_text(), side, arm_meshes_directory, pad_meshes_directory)
            )
    return arm_urdf


_WXAI_MESH_DEFAULT = '<mesh maxhullvert="64"/>'


def wxai_follower_without_mesh_default(model_xml: str) -> str:
    """Menagerie's WidowX AI follower MJCF without its mesh default (`maxhullvert`, which only bounds collision hulls),
    which MuJoCo 3.1 does not read."""
    if model_xml.count(_WXAI_MESH_DEFAULT) != 1:
        raise ValueError(f"the WidowX AI model does not have exactly one {_WXAI_MESH_DEFAULT}")
    return model_xml.replace(_WXAI_MESH_DEFAULT, "")


def trossen_wxai_arm_model() -> pathlib.Path:
    """Menagerie's WidowX AI follower arm (`wxai_follower_without_mesh_default`), cached next to the original."""
    source = _pinned_checkout_path(
        MENAGERIE_URL, TROSSEN_WXAI_MENAGERIE_COMMIT, "mujoco_menagerie", "trossen_wxai/wxai_follower.xml"
    )
    patched = source.with_name("optimist_wxai_follower.xml")
    with filelock.FileLock(str(patched) + ".lock"):
        if not patched.is_file():
            patched.write_text(wxai_follower_without_mesh_default(source.read_text()))
    return patched


YAM_ARM_JOINTS: tuple[str, ...] = tuple(f"joint{index}" for index in range(1, 7))


def yam_with_joint_ranges(model_xml: str, joint_ranges: at.Float[np.ndarray, "6 2"]) -> str:
    """Menagerie's I2RT YAM MJCF with the arm joints' ranges replaced by `joint_ranges` (rad, `YAM_ARM_JOINTS` order,
    lower then upper).

    Menagerie's ranges are narrower than the vendored URDF's that `yam_kinematics` clips to (joint 1 stops at 3.054 rad
    rather than 3.13), so recorded poses in between would otherwise be unreachable by IK.
    """
    if joint_ranges.shape != (len(YAM_ARM_JOINTS), 2):
        raise ValueError(f"expected [{len(YAM_ARM_JOINTS)}, 2] joint ranges, got {joint_ranges.shape}")
    root = ET.fromstring(model_xml)
    joints = {joint.get("name"): joint for joint in root.iter("joint")}
    missing = set(YAM_ARM_JOINTS) - set(joints)
    if missing:
        raise ValueError(f"the YAM model lacks joints {sorted(missing)}")
    for name, (lower, upper) in zip(YAM_ARM_JOINTS, joint_ranges, strict=True):
        joints[name].set("range", f"{lower:.6g} {upper:.6g}")
    return ET.tostring(root, encoding="unicode")


def yam_arm_model() -> pathlib.Path:
    """Menagerie's I2RT YAM with the vendored URDF's joint ranges (`yam_with_joint_ranges`), cached next to the
    original."""
    source = menagerie_path("i2rt_yam/yam.xml")
    patched = source.with_name("optimist_yam.xml")
    with filelock.FileLock(str(patched) + ".lock"):
        if not patched.is_file():
            patched.write_text(yam_with_joint_ranges(source.read_text(), _yam_kinematics.parse_joint_limits()))
    return patched


_LFS_POINTER_PREFIX = b"version https://git-lfs"


def _genie_sim_url(relative_path: str, *, lfs: bool) -> str:
    host = "media.githubusercontent.com/media" if lfs else "raw.githubusercontent.com"
    return f"https://{host}/{GENIE_SIM_REPOSITORY}/{GENIE_SIM_COMMIT}/{relative_path}"


def genie_sim_file(relative_path: str) -> pathlib.Path:
    """A file of AgiBot's genie_sim at `GENIE_SIM_COMMIT`, downloaded once into the optimist cache.

    A file stored in Git LFS (the meshes) is fetched from GitHub's media endpoint and checked against its pointer's
    SHA-256, so anything served in the object's place (an error page once the repository's LFS bandwidth runs out, say)
    is rejected rather than read as a mesh.
    """
    path = _download.maybe_download(_genie_sim_url(relative_path, lfs=False))
    content = path.read_bytes()
    if not content.startswith(_LFS_POINTER_PREFIX):
        return path
    fields = dict(line.split(" ", 1) for line in content.decode().splitlines() if " " in line)
    expected_digest = fields["oid"].removeprefix("sha256:")
    path = _download.maybe_download(_genie_sim_url(relative_path, lfs=True))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_digest:
        raise ValueError(
            f"genie_sim's {relative_path} at {path} has SHA-256 {digest}, not its LFS pointer's {expected_digest}; "
            "delete the file to download it again"
        )
    return path


AGIBOT_SIDES: tuple[str, str] = ("l", "r")


def _g2_arm_links(side: str) -> dict[str, str | None]:
    """The links of one G2 arm, from the shared `arm_base_link` to the gripper, each with its mesh in the ROS package
    (relative to `_GENIE_SIM_G2_MESHES`) or None when it has none."""
    gripper = "gripper/omnipicker/convex"
    return {
        "arm_base_link": None,
        **{f"arm_{side}_link{index}": f"arm/crs/arm_link{index}.STL" for index in range(1, 8)},
        f"arm_{side}_end_link": None,
        f"gripper_{side}_camera_link": f"{gripper}/camera_link.STL",
        f"gripper_{side}_base_link": f"{gripper}/base_link.STL",
        **{
            f"gripper_{side}_{finger}_link{index}": f"{gripper}/{finger}_link{index}.STL"
            for finger in ("inner", "outer")
            for index in range(1, 5)
        },
        f"gripper_{side}_center_link": None,
    }


def one_g2_arm_urdf(robot_urdf: str, side: str, meshes_directory: pathlib.Path) -> str:
    """One arm of genie_sim's G2 description (`side` "l" or "r"), from the shared `arm_base_link` to the gripper.

    MuJoCo reads the result: collision geometry is dropped and the visual meshes (unpublished FBX files) are replaced
    by the ROS package's STL meshes under `meshes_directory`, the arm's (`arm/crs`, the same for both arms) and the
    Omnipicker's convex parts (the package draws its gripper from Collada, which MuJoCo reads no more than FBX).
    """
    if side not in AGIBOT_SIDES:
        raise ValueError(f"G2 side must be one of {AGIBOT_SIDES}, got {side!r}")
    links = _g2_arm_links(side)
    source = ET.fromstring(robot_urdf)
    robot = ET.Element("robot", name=f"g2_{side}_arm")
    mujoco_element = ET.SubElement(robot, "mujoco")
    ET.SubElement(mujoco_element, "compiler", discardvisual="false", strippath="false", fusestatic="false")
    for link in source.findall("link"):
        name = link.get("name")
        if name not in links:
            continue
        for element in [*link.findall("collision"), *link.findall("visual")]:
            link.remove(element)
        mesh = links[name]
        if mesh is not None:
            visual = ET.SubElement(link, "visual")
            ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=str(meshes_directory / mesh))
        robot.append(link)
    for joint in source.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        assert parent is not None
        assert child is not None
        if parent.get("link") in links and child.get("link") in links:
            robot.append(joint)
    missing = set(links) - {link.get("name") for link in robot.findall("link")}
    if missing:
        raise ValueError(f"G2 description lacks {sorted(missing)}")
    return ET.tostring(robot, encoding="unicode")


def agibot_g2_arm_model(side: str) -> pathlib.Path:
    """A MuJoCo-readable URDF of one G2 arm (`one_g2_arm_urdf`), cached next to the meshes."""
    robot_urdf = genie_sim_file(_GENIE_SIM_G2_URDF)
    for mesh in _g2_arm_links(side).values():
        if mesh is not None:
            genie_sim_file(f"{_GENIE_SIM_G2_MESHES}/{mesh}")
    meshes_directory = _download.cached_path_for(_genie_sim_url(_GENIE_SIM_G2_MESHES, lfs=True))
    arm_urdf = meshes_directory / f"optimist_g2_{side}_arm.urdf"
    with filelock.FileLock(str(arm_urdf) + ".lock"):
        if not arm_urdf.is_file():
            arm_urdf.write_text(one_g2_arm_urdf(robot_urdf.read_text(), side, meshes_directory))
    return arm_urdf


# Every AgiBot Beta task in the training mix uses the 120s gripper (`agibot_beta_lerobot_dataset.BETA_GRIPPER_MODEL`).
_G1_GRIPPER_MODEL: _agibot_g1_kinematics.GripperModel = "120s"
# The schematic G1 gripper's parts along link7 +z (m) and each finger's travel from closed to fully open (m).
_G1_PALM_LENGTH = 0.05
_G1_FINGER_TIP_PAST_GRASP_POINT = 0.015
G1_FINGER_OPEN_TRAVEL = 0.04


def _tube_mesh(
    start: at.Float[np.ndarray, " 3"], end: at.Float[np.ndarray, " 3"], radius: float, num_sides: int = 12
) -> tuple[at.Float[np.ndarray, "v 3"], at.Int[np.ndarray, "f 3"]]:
    """A closed prism of `num_sides` sides and `radius` from `start` to `end`: its vertices and triangles."""
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        raise ValueError("a tube needs distinct ends")
    axis = axis / length
    not_parallel = np.array((1.0, 0.0, 0.0)) if abs(axis[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
    first = np.cross(axis, not_parallel)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    angles = 2 * np.pi * np.arange(num_sides) / num_sides
    ring = radius * (np.cos(angles)[:, None] * first + np.sin(angles)[:, None] * second)
    vertices = np.concatenate([start + ring, end + ring, start[None], end[None]])
    faces = []
    for index in range(num_sides):
        following = (index + 1) % num_sides
        faces += [(index, following, num_sides + following), (index, num_sides + following, num_sides + index)]
        faces += [(2 * num_sides, following, index), (2 * num_sides + 1, num_sides + index, num_sides + following)]
    return vertices, np.array(faces)


def _box_mesh(
    low: at.Float[np.ndarray, " 3"], high: at.Float[np.ndarray, " 3"]
) -> tuple[at.Float[np.ndarray, "8 3"], at.Int[np.ndarray, "12 3"]]:
    """An axis-aligned box between corners `low` and `high`: its vertices and triangles."""
    corners = np.array([[(high if (index >> axis) & 1 else low)[axis] for axis in range(3)] for index in range(8)])
    faces = [
        (0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6),
        (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7),
        (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5),
    ]  # fmt: skip
    return corners, np.array(faces)


def _urdf_origin(joint: ET.Element) -> tuple[at.Float[np.ndarray, " 3"], at.Float[np.ndarray, " 4"]]:
    """A URDF joint's origin: translation and MuJoCo (wxyz) quaternion."""
    origin = joint.find("origin")
    xyz = np.zeros(3) if origin is None else np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    rpy = np.zeros(3) if origin is None else np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    return xyz, xyzw[[3, 0, 1, 2]]


def _mjcf_numbers(values: at.Num[np.ndarray, ...] | Sequence[float]) -> str:
    """`values`, flattened, as the space-separated list an MJCF attribute takes."""
    return " ".join(f"{value:.6g}" for value in np.asarray(values).ravel())


def one_g1_arm_schematic_mjcf(robot_urdf: str, side: str, grasp_point_in_link7: at.Float[np.ndarray, " 3"]) -> str:
    """A schematic MJCF of one arm of genie_sim's G1 description (`side` "l" or "r"), from its mount
    (`arm_{side}_base_link`) to a two-finger gripper on `arm_{side}_link7`.

    AgiBot publishes no G1 meshes MuJoCo reads (only FBX files outside the repository and USD assets), so the arm keeps
    the description's exact joints and draws each link as a tube to the next joint, with a short cylinder along each
    joint's z axis (every G1 arm joint turns about z). The gripper is a palm on link7 and two fingers sliding along
    link7 x, which is how the real grippers' fingers open (`agibot_g1_kinematics.GRIPPER_AXES_IN_LINK7`), reaching
    just past `grasp_point_in_link7`.
    """
    if side not in AGIBOT_SIDES:
        raise ValueError(f"G1 side must be one of {AGIBOT_SIDES}, got {side!r}")
    source = ET.fromstring(robot_urdf)
    joints_by_child = {}
    for joint in source.findall("joint"):
        child = joint.find("child")
        assert child is not None
        joints_by_child[child.get("link")] = joint
    chain = [f"arm_{side}_link{index}" for index in range(1, 8)]
    missing = [link for link in chain if link not in joints_by_child]
    if missing:
        raise ValueError(f"G1 description lacks {missing}")
    root = ET.Element("mujoco", model=f"g1_{side}_arm_schematic")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "material", name="link", rgba="0.85 0.86 0.88 1")
    ET.SubElement(assets, "material", name="joint", rgba="0.25 0.27 0.3 1")
    parent = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=f"arm_{side}_base_link")

    def add_mesh(
        body: ET.Element, vertices: at.Float[np.ndarray, "v 3"], faces: at.Int[np.ndarray, "f 3"], material: str
    ) -> None:
        name = f"part{len(assets.findall('mesh'))}"
        ET.SubElement(assets, "mesh", name=name, vertex=_mjcf_numbers(vertices), face=_mjcf_numbers(faces))
        ET.SubElement(body, "geom", type="mesh", mesh=name, material=material, group="1", contype="0", conaffinity="0")

    def add_inertial(body: ET.Element) -> None:
        ET.SubElement(body, "inertial", pos="0 0 0", mass="0.1", diaginertia="1e-4 1e-4 1e-4")

    add_inertial(parent)
    first_position, _ = _urdf_origin(joints_by_child[chain[0]])
    add_mesh(parent, *_tube_mesh(np.zeros(3), first_position, 0.05), "link")
    for index, link in enumerate(chain):
        joint = joints_by_child[link]
        position, quaternion = _urdf_origin(joint)
        body = ET.SubElement(parent, "body", name=link, pos=_mjcf_numbers(position), quat=_mjcf_numbers(quaternion))
        add_inertial(body)
        limit = joint.find("limit")
        if joint.get("type") != "revolute" or limit is None:
            raise ValueError(f"G1 joint {joint.get('name')} is not a limited revolute joint")
        axis = joint.find("axis")
        ET.SubElement(
            body,
            "joint",
            name=str(joint.get("name")),
            type="hinge",
            axis="0 0 1" if axis is None else str(axis.get("xyz")),
            range=f"{limit.get('lower')} {limit.get('upper')}",
        )
        add_mesh(body, *_tube_mesh(np.array((0.0, 0.0, -0.045)), np.array((0.0, 0.0, 0.045)), 0.045), "joint")
        if index + 1 < len(chain):
            next_position, _ = _urdf_origin(joints_by_child[chain[index + 1]])
            if np.linalg.norm(next_position) > 1e-6:
                add_mesh(body, *_tube_mesh(np.zeros(3), next_position, 0.035), "link")
        parent = body
    grasp_z = float(grasp_point_in_link7[2])
    if not np.allclose(grasp_point_in_link7[:2], 0.0) or grasp_z <= _G1_PALM_LENGTH:
        raise ValueError(
            f"the schematic gripper needs a grasp point on link7 +z past its palm, got {grasp_point_in_link7}"
        )
    link7 = parent
    add_mesh(link7, *_box_mesh(np.array((-0.05, -0.035, 0.0)), np.array((0.05, 0.035, _G1_PALM_LENGTH))), "joint")
    for finger, sign in (("a", 1.0), ("b", -1.0)):
        body = ET.SubElement(link7, "body", name=f"arm_{side}_finger_{finger}")
        add_inertial(body)
        ET.SubElement(
            body,
            "joint",
            name=f"arm_{side}_finger_{finger}",
            type="slide",
            axis=_mjcf_numbers((sign, 0.0, 0.0)),
            range=f"0 {G1_FINGER_OPEN_TRAVEL}",
        )
        inner, outer = sign * 0.004, sign * 0.016
        add_mesh(
            body,
            *_box_mesh(
                np.array((min(inner, outer), -0.015, _G1_PALM_LENGTH)),
                np.array((max(inner, outer), 0.015, grasp_z + _G1_FINGER_TIP_PAST_GRASP_POINT)),
            ),
            "link",
        )
    return ET.tostring(root, encoding="unicode")


def agibot_g1_arm_model(side: str) -> pathlib.Path:
    """The schematic MJCF of one G1 arm with the 120s gripper (`one_g1_arm_schematic_mjcf`), cached next to the
    description. The file name carries the grasp point, so a model cached for another grasp point is not reused."""
    robot_urdf = genie_sim_file(_GENIE_SIM_G1_URDF)
    grasp_point_in_link7 = _agibot_g1_kinematics.GRASP_POINT_IN_LINK7[_G1_GRIPPER_MODEL]
    model = robot_urdf.with_name(f"optimist_g1_{side}_arm_schematic_grasp{grasp_point_in_link7[2]:.4f}.xml")
    with filelock.FileLock(str(model) + ".lock"):
        if not model.is_file():
            model.write_text(one_g1_arm_schematic_mjcf(robot_urdf.read_text(), side, grasp_point_in_link7))
    return model


@dataclasses.dataclass(frozen=True)
class GripperJoint:
    """A gripper joint's value with the gripper fully closed and fully open; drawn by linear interpolation."""

    name: str
    closed: float
    open: float


@dataclasses.dataclass(frozen=True)
class GraspFrame:
    """The grasp point (m) and gripper axes of the unified gripper convention, in the flange body's frame.

    `axes_in_flange` columns are the approach, jaw and up axes. `stretched_finger_bodies` names finger bodies whose
    meshes are lengthened along the approach axis until their tips reach the grasp point, for rigs whose fingers are
    longer than the model's.
    """

    flange_body: str
    point_in_flange: tuple[float, float, float]
    axes_in_flange: _unified_spaces.Matrix3x3
    stretched_finger_bodies: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ArmSpec:
    """One arm of a robot: its MuJoCo model and how our data's joints and gripper map onto it.

    `model_path` is relative to Menagerie when it does not start with "/"; a function returns the model file of a
    robot from elsewhere (`agilex_piper_arm_model`). `root_body` is moved to the model's origin, so the arm's base
    frame is the frame callers place with a base transform. `gripper_joints` are the joints a gripper opening moves;
    an arm drawn without its gripper has none, and ignores the opening. `visual_geom_groups` selects the mesh geoms
    that are drawn (Menagerie puts collision geoms in group 3). `home_joints` (rad) seeds the IK search, which prefers
    solutions near it, and is the pose at which stretched fingers are fit to the grasp point. `body_quats` replaces
    bodies' orientations relative to their parents (MuJoCo's wxyz order), for rigs that mount a part differently from
    the model.
    """

    name: str
    model_path: str | Callable[[], pathlib.Path]
    root_body: str
    arm_joints: tuple[str, ...]
    gripper_joints: tuple[GripperJoint, ...]
    visual_geom_groups: tuple[int, ...]
    home_joints: tuple[float, ...]
    grasp_frame: GraspFrame | None = None
    body_quats: tuple[tuple[str, tuple[float, float, float, float]], ...] = ()

    def __post_init__(self):
        if len(self.home_joints) != len(self.arm_joints):
            raise ValueError(f"{self.name}: {len(self.home_joints)} home joints for {len(self.arm_joints)} arm joints")


def _vector3(vector: at.Float[np.ndarray, " 3"]) -> tuple[float, float, float]:
    return float(vector[0]), float(vector[1]), float(vector[2])


def _matrix3x3(matrix: at.Float[np.ndarray, "3 3"]) -> _unified_spaces.Matrix3x3:
    return _vector3(matrix[0]), _vector3(matrix[1]), _vector3(matrix[2])


# Menagerie's xArm Gripper closes its driver, finger and knuckle joints together over [0, 0.85] rad.
_XARM_GRIPPER_JOINTS = tuple(
    GripperJoint(f"{side}_{part}_joint", closed=0.85, open=0.0)
    for side in ("left", "right")
    for part in ("driver", "finger", "inner_knuckle")
)

# Menagerie's WidowX AI gripper slides each finger's carriage from 0 (pads touching) to 0.045 m; FineART records the
# opening per finger, 0 to 0.04 m.
_WXAI_GRIPPER_JOINTS = (
    GripperJoint("left_carriage_joint", closed=0.0, open=0.04),
    GripperJoint("right_carriage_joint", closed=0.0, open=0.04),
)

# Menagerie's Franka Hand opens each finger 0.04 m.
_PANDA_GRIPPER_JOINTS = (
    GripperJoint("finger_joint1", closed=0.0, open=0.04),
    GripperJoint("finger_joint2", closed=0.0, open=0.04),
)
_FRANKA_HOME_JOINTS = (0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785)
# The Franka flange (Polymetis' end-effector frame): link7 moved 0.107 m along its z, not turned. Menagerie's
# `panda_nohand.xml` puts its `attachment` body at the same point but turned 135 degrees about z.
_FRANKA_FLANGE_POSITION_IN_LINK7 = np.array((0.0, 0.0, 0.107))

# Menagerie's UR5e `attachment_site` (the tool flange) in `wrist_3_link`: 0.1 m along y, turned -90 degrees about x so
# that its z axis points along wrist_3_link's y.
_UR5E_ATTACHMENT_SITE_POSITION_IN_WRIST_3 = np.array((0.0, 0.1, 0.0))
_UR5E_ATTACHMENT_SITE_ROTATION_IN_WRIST_3 = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))

# Menagerie's YAM gripper slides its two fingers from touching on the flange axis (0) to 75 mm apart.
_YAM_GRIPPER_JOINTS = (
    GripperJoint("left_finger", closed=0.0, open=0.037524),
    GripperJoint("right_finger", closed=0.0, open=-0.037524),
)
# `yam_kinematics`' gripper axes in link_6: approach +z, jaw +x (the fingers slide along x), up +y (toward the wrist
# camera).
YAM_GRIPPER_AXES_IN_LINK6: _unified_spaces.Matrix3x3 = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

# The Omnipicker's linkage, as the G2 ROS package's `mimic` multipliers move it with the inner finger's first joint
# (`inner_joint1`, 0 fully closed to -45 degrees fully open).
_G2_GRIPPER_JOINT_MULTIPLIERS = (
    ("inner_joint1", 1.0),
    ("inner_joint3", 0.1),
    ("inner_joint4", 0.25),
    ("inner_joint0", -0.7),
    ("outer_joint1", -1.0),
    ("outer_joint3", 0.1),
    ("outer_joint4", -0.25),
    ("outer_joint0", 0.7),
)
# The description numbers each joint: `idx<number>_gripper_<side>_<joint>`.
_G2_GRIPPER_JOINT_NUMBERS = {
    "l": {
        "inner_joint1": 31,
        "inner_joint3": 32,
        "inner_joint4": 33,
        "inner_joint0": 39,
        "outer_joint1": 41,
        "outer_joint3": 42,
        "outer_joint4": 43,
        "outer_joint0": 49,
    },
    "r": {
        "inner_joint1": 71,
        "inner_joint3": 72,
        "inner_joint4": 73,
        "inner_joint0": 79,
        "outer_joint1": 81,
        "outer_joint3": 82,
        "outer_joint4": 83,
        "outer_joint0": 89,
    },
}
_G2_GRIPPER_OPEN_INNER_JOINT1 = -np.pi / 4


ARM_SPECS: dict[str, ArmSpec] = {
    # xarm_real: Menagerie's link7 is xarm_ros2's link_eef. The rig's fingers are extended to a 0.215 m TCP.
    "xarm7": ArmSpec(
        name="xarm7",
        model_path="ufactory_xarm7/xarm7.xml",
        root_body="link_base",
        arm_joints=tuple(f"joint{index}" for index in range(1, 8)),
        gripper_joints=_XARM_GRIPPER_JOINTS,
        visual_geom_groups=(0, 2),
        home_joints=(0.0, -0.3, 0.0, 0.9, 0.0, 1.2, 0.0),
        grasp_frame=GraspFrame(
            flange_body="link7",
            point_in_flange=_unified_spaces.XARM_REAL_GRASP_POINT_IN_LINK_EEF,
            axes_in_flange=_unified_spaces.XARM_GRIPPER_AXES_IN_LINK_EEF,
            stretched_finger_bodies=("left_finger", "right_finger"),
        ),
    ),
    # RoboMIND 2.0 Franka: the hand sits on link7 without Menagerie's -45 degree turn.
    "robomind_franka": ArmSpec(
        name="robomind_franka",
        model_path="franka_emika_panda/panda.xml",
        root_body="link0",
        arm_joints=tuple(f"joint{index}" for index in range(1, 8)),
        gripper_joints=_PANDA_GRIPPER_JOINTS,
        visual_geom_groups=(2,),
        home_joints=_FRANKA_HOME_JOINTS,
        grasp_frame=GraspFrame(
            flange_body="link7",
            point_in_flange=_unified_spaces.ROBOMIND_FRANKA_GRASP_POINT_IN_LINK7,
            axes_in_flange=_unified_spaces.ROBOMIND_FRANKA_GRIPPER_AXES_IN_LINK7,
        ),
        body_quats=(("hand", (1.0, 0.0, 0.0, 0.0)),),
    ),
    # AgileX's dual-arm robots (RoboCOIN Split_aloha and Cobot_Magic, RoboMIND 2.0 AgileX): one PiPER arm from its
    # mount, with the grasp point and gripper axes of `agilex_aloha_kinematics`.
    "agilex_piper": ArmSpec(
        name="agilex_piper",
        model_path=agilex_piper_arm_model,
        root_body="fl_base_link",
        arm_joints=tuple(f"fl_joint{index}" for index in range(1, 7)),
        gripper_joints=(
            GripperJoint("fl_joint7", closed=0.0, open=0.04),
            GripperJoint("fl_joint8", closed=0.0, open=-0.04),
        ),
        visual_geom_groups=(1,),
        home_joints=(0.0, 0.5, -0.5, 0.0, 0.0, 0.0),
        grasp_frame=GraspFrame(
            flange_body="fl_link6",
            point_in_flange=_vector3(_agilex_kinematics.GRASP_POINT_IN_LINK6),
            axes_in_flange=_matrix3x3(_agilex_kinematics.GRIPPER_AXES_IN_LINK6),
        ),
    ),
    # FineART's Trossen Stationary AI: two WidowX AI arms, each from its base (`trossen_wxai_arm_model`).
    "trossen_wxai": ArmSpec(
        name="trossen_wxai",
        model_path=trossen_wxai_arm_model,
        root_body="base_link",
        arm_joints=tuple(f"joint_{index}" for index in range(6)),
        gripper_joints=_WXAI_GRIPPER_JOINTS,
        visual_geom_groups=(1,),
        home_joints=(0.0, 1.2, 0.9, -0.2, 0.0, 0.0),
        grasp_frame=GraspFrame(
            flange_body="link_6",
            point_in_flange=_unified_spaces.TROSSEN_WXAI_GRASP_POINT_IN_LINK6,
            axes_in_flange=_unified_spaces.TROSSEN_WXAI_GRIPPER_AXES_IN_LINK6,
        ),
    ),
    # RealSource World's RS-02: each RM75 arm from its mount, with the RS-02 gripper (`rs02_arm_model`). The gripper
    # linkage is one actuated joint (0 closed to 1 open) that the description's other finger joints mimic; MuJoCo
    # reads no mimic joints, so each finger joint is listed with the value that opens the two pads symmetrically.
    **{
        f"realsource_rm75_{arm}": ArmSpec(
            name=f"realsource_rm75_{arm}",
            model_path=functools.partial(rs02_arm_model, side),
            root_body=f"{side}_base_link",
            arm_joints=tuple(f"{side}_joint{index}" for index in range(1, 8)),
            gripper_joints=tuple(
                GripperJoint(f"{side}tool_{joint}_Joint", closed=0.0, open=opened)
                for joint, opened in (
                    ("Left_1", 1.0),
                    ("Left_Support", 1.0),
                    ("Left_2", 1.0),
                    ("Right_1", -1.0),
                    ("Right_Support", 1.0),
                    ("Right_2", 1.0),
                )
            ),
            visual_geom_groups=(1,),
            home_joints=(0.0, 0.6, 0.0, 1.2, 0.0, 0.6, 0.0),
            grasp_frame=GraspFrame(
                flange_body=f"{side.upper()}_Link_7",
                point_in_flange=_unified_spaces.REALSOURCE_GRASP_POINT_IN_LINK7,
                axes_in_flange=axes,
            ),
        )
        for arm, side, axes in (
            ("left", "l", _unified_spaces.REALSOURCE_LEFT_GRIPPER_AXES_IN_LINK7),
            ("right", "r", _unified_spaces.REALSOURCE_RIGHT_GRIPPER_AXES_IN_LINK7),
        )
    },
    # MolmoYAM, ABC and WorldEngine's I2RT YAM arms (`yam_arm_model`), one spec per gripper: the linear grippers close
    # on the flange axis, the crank grippers 4.1 cm to its side (`yam_kinematics.YAM_GRASP_POINT_IN_FLANGE`). The
    # model's fingers are the linear gripper's, so a crank arm is drawn right but its fingers off the grasp point.
    **{
        f"yam_{gripper_type}": ArmSpec(
            name=f"yam_{gripper_type}",
            model_path=yam_arm_model,
            root_body="arm",
            arm_joints=YAM_ARM_JOINTS,
            gripper_joints=_YAM_GRIPPER_JOINTS,
            visual_geom_groups=(2,),
            home_joints=(0.0, 1.047, 1.047, 0.0, 0.0, 0.0),
            grasp_frame=GraspFrame(
                flange_body="link_6",
                point_in_flange=_vector3(_yam_kinematics.YAM_GRASP_POINT_IN_FLANGE[gripper_type]),
                axes_in_flange=YAM_GRIPPER_AXES_IN_LINK6,
            ),
        )
        for gripper_type in ("linear", "crank")
    },
    # AgiBot World's G2 (`agibot_g2_arm_model`): each arm from the shared `arm_base_link`, the frame
    # `agibot_g2_kinematics` works in, with the Omnipicker. The description mounts the gripper and its camera a quarter
    # turn from the real ones (`agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK`), so both are turned to open the
    # fingers along the grasp frame's jaw axis and put the camera on its up side. `gripper_{side}_center_link` only
    # translates `arm_{side}_end_link`, so its gripper axes and offset hold in the end link.
    **{
        f"agibot_g2_{arm}": ArmSpec(
            name=f"agibot_g2_{arm}",
            model_path=functools.partial(agibot_g2_arm_model, side),
            root_body="arm_base_link",
            arm_joints=tuple(f"idx{first_joint_number + index}_arm_{side}_joint{index}" for index in range(1, 8)),
            gripper_joints=tuple(
                GripperJoint(
                    f"idx{_G2_GRIPPER_JOINT_NUMBERS[side][joint]}_gripper_{side}_{joint}",
                    closed=0.0,
                    open=multiplier * _G2_GRIPPER_OPEN_INNER_JOINT1,
                )
                for joint, multiplier in _G2_GRIPPER_JOINT_MULTIPLIERS
            ),
            visual_geom_groups=(1,),
            home_joints=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            grasp_frame=GraspFrame(
                flange_body=f"arm_{side}_end_link",
                point_in_flange=_vector3(_agibot_g2_kinematics.GRIPPER_CENTER_OFFSET),
                axes_in_flange=_matrix3x3(_agibot_g2_kinematics.GRIPPER_AXES_IN_CENTER_LINK),
            ),
            body_quats=(
                (f"gripper_{side}_base_link", (1.0, 0.0, 0.0, 0.0)),
                (f"gripper_{side}_camera_link", (0.0, 0.0, 0.0, 1.0)),
            ),
        )
        for arm, side, first_joint_number in (("left", "l", 20), ("right", "r", 60))
    },
    # AgiBot Beta's G1 with the 120s gripper, drawn schematically (`agibot_g1_arm_model`): each arm from its mount.
    **{
        f"agibot_g1_{arm}": ArmSpec(
            name=f"agibot_g1_{arm}",
            model_path=functools.partial(agibot_g1_arm_model, side),
            root_body=f"arm_{side}_base_link",
            arm_joints=tuple(f"idx{first_joint_number + index}_arm_{side}_joint{index}" for index in range(1, 8)),
            gripper_joints=tuple(
                GripperJoint(f"arm_{side}_finger_{finger}", closed=0.0, open=G1_FINGER_OPEN_TRAVEL) for finger in "ab"
            ),
            visual_geom_groups=(1,),
            home_joints=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            grasp_frame=GraspFrame(
                flange_body=f"arm_{side}_link7",
                point_in_flange=_vector3(_agibot_g1_kinematics.GRASP_POINT_IN_LINK7[_G1_GRIPPER_MODEL]),
                axes_in_flange=_matrix3x3(_agibot_g1_kinematics.GRIPPER_AXES_IN_LINK7),
            ),
        )
        for arm, side, first_joint_number in (("left", "l", 20), ("right", "r", 60))
    },
    # OpenNeoData's UR5e records its flange, Menagerie's `attachment_site`. NeoteAI's tactile gripper has no model, so
    # only the arm is drawn.
    "openneodata_ur5e": ArmSpec(
        name="openneodata_ur5e",
        model_path="universal_robots_ur5e/ur5e.xml",
        root_body="base",
        arm_joints=(
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ),
        gripper_joints=(),
        visual_geom_groups=(2,),
        home_joints=(0.0, -1.57, 1.57, -1.57, -1.57, 0.0),
        grasp_frame=GraspFrame(
            flange_body="wrist_3_link",
            point_in_flange=_vector3(
                _UR5E_ATTACHMENT_SITE_POSITION_IN_WRIST_3
                + _UR5E_ATTACHMENT_SITE_ROTATION_IN_WRIST_3
                @ np.array(_unified_spaces.OPENNEODATA_UR5E_GRASP_POINT_IN_TOOL)
            ),
            axes_in_flange=_matrix3x3(
                _UR5E_ATTACHMENT_SITE_ROTATION_IN_WRIST_3
                @ np.array(_unified_spaces.OPENNEODATA_UR5E_GRIPPER_AXES_IN_TOOL)
            ),
        ),
    ),
    # OpenNeoData's Flexiv Rizon 4s, drawn with Menagerie's Rizon 4 (the same kinematics). Its recorded tool frame is
    # 0.231 m along link7's z, turned about z by an angle the pose fit cannot separate from the base's yaw, so the arm
    # is posed from joints only and grasp points come from the recorded poses.
    "openneodata_flexiv": ArmSpec(
        name="openneodata_flexiv",
        model_path="flexiv_rizon4/flexiv_rizon4.xml",
        root_body="base",
        arm_joints=tuple(f"joint{index}" for index in range(1, 8)),
        gripper_joints=(),
        visual_geom_groups=(0,),
        home_joints=(0.0, -0.7, 0.0, 1.57, 0.0, 0.7, 0.0),
    ),
    # DROID's Panda and FR3 arms record the flange (`_FRANKA_FLANGE_POSITION_IN_LINK7`; matches forward kinematics to
    # 1e-5). The Robotiq 2F-85 is not drawn.
    **{
        name: ArmSpec(
            name=name,
            model_path=model_path,
            root_body=f"{prefix}link0",
            arm_joints=tuple(f"{prefix}joint{index}" for index in range(1, 8)),
            gripper_joints=(),
            visual_geom_groups=(2,),
            home_joints=_FRANKA_HOME_JOINTS,
            grasp_frame=GraspFrame(
                flange_body=f"{prefix}link7",
                point_in_flange=_vector3(
                    _FRANKA_FLANGE_POSITION_IN_LINK7 + np.array(_unified_spaces.DROID_GRASP_POINT_IN_FLANGE)
                ),
                axes_in_flange=_unified_spaces.DROID_GRIPPER_AXES_IN_FLANGE,
            ),
        )
        for name, model_path, prefix in (
            ("droid_panda", "franka_emika_panda/panda_nohand.xml", ""),
            ("droid_fr3", "franka_fr3/fr3.xml", "fr3_"),
        )
    },
}


@dataclasses.dataclass(frozen=True)
class VisualMesh:
    """A visual mesh in its geom's frame: vertices (m), triangles as vertex indices, and its color in [0, 1]."""

    vertices: at.Float[np.ndarray, "v 3"]
    faces: at.Int[np.ndarray, "f 3"]
    rgb: at.Float[np.ndarray, " 3"]


@dataclasses.dataclass(frozen=True)
class IkSolution:
    """Joint angles (rad) per pose, with the grasp-point distance (m) and gripper-axes angle (deg) left over."""

    joints: at.Float[np.ndarray, "t j"]
    position_residuals: at.Float[np.ndarray, " t"]
    rotation_residuals_deg: at.Float[np.ndarray, " t"]


class ArmModel:
    """Forward and inverse kinematics and visual meshes of one arm, posed in the arm's base frame.

    IK keeps the arm joints within `lower` and `upper` (rad): the model's ranges widened by `joint_limit_margin` on
    each side, or [-2 pi, 2 pi] for an unlimited joint. Recorded joints can rest just past a description's limits
    (RoboCOIN's AgileX arms at rest read up to ~0.03 rad beyond the PiPER's), where a pose clipped to the limits would
    miss the recorded grasp pose by centimetres. Gripper openings are fractions, 0 closed to 1 open.
    """

    def __init__(self, spec: ArmSpec, *, joint_limit_margin: float = 0.0):
        self.spec = spec
        if callable(spec.model_path):
            path = spec.model_path()
        else:
            path = pathlib.Path(spec.model_path)
            if not path.is_absolute():
                path = menagerie_path(spec.model_path)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        root = self.model.body(spec.root_body).id
        self.model.body_pos[root] = 0.0
        self.model.body_quat[root] = (1.0, 0.0, 0.0, 0.0)
        for body, quaternion in spec.body_quats:
            self.model.body_quat[self.model.body(body).id] = quaternion
        self.data = mujoco.MjData(self.model)
        arm_joint_ids = [self.model.joint(name).id for name in spec.arm_joints]
        self._arm_qpos = self.model.jnt_qposadr[arm_joint_ids]
        self._arm_dofs = self.model.jnt_dofadr[arm_joint_ids]
        self._gripper_qpos = np.array(
            [self.model.jnt_qposadr[self.model.joint(joint.name).id] for joint in spec.gripper_joints], dtype=int
        )
        self._gripper_closed = np.array([joint.closed for joint in spec.gripper_joints])
        self._gripper_open = np.array([joint.open for joint in spec.gripper_joints])
        self.lower: at.Float[np.ndarray, " j"] = self.model.jnt_range[arm_joint_ids, 0].copy()
        self.upper: at.Float[np.ndarray, " j"] = self.model.jnt_range[arm_joint_ids, 1].copy()
        unlimited = ~self.model.jnt_limited[arm_joint_ids].astype(bool)
        self.lower[unlimited], self.upper[unlimited] = -2 * np.pi, 2 * np.pi
        if joint_limit_margin < 0:
            raise ValueError(f"joint_limit_margin must be non-negative, got {joint_limit_margin}")
        self.lower[~unlimited] -= joint_limit_margin
        self.upper[~unlimited] += joint_limit_margin
        self.home: at.Float[np.ndarray, " j"] = np.array(spec.home_joints)
        self.visual_geoms = [
            geom
            for geom in range(self.model.ngeom)
            if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            and int(self.model.geom_group[geom]) in spec.visual_geom_groups
        ]
        if not self.visual_geoms:
            raise ValueError(f"{spec.name}: no mesh geoms in groups {spec.visual_geom_groups}")
        if spec.grasp_frame is not None:
            self._flange_body_id = self.model.body(spec.grasp_frame.flange_body).id
            self._grasp_point_in_flange = np.array(spec.grasp_frame.point_in_flange)
            self._axes_in_flange = np.array(spec.grasp_frame.axes_in_flange)

    @property
    def num_arm_joints(self) -> int:
        return len(self.spec.arm_joints)

    def _set_joints(self, joints: at.Float[np.ndarray, " j"], gripper_open: float = 1.0) -> None:
        self.data.qpos[self._arm_qpos] = joints
        fraction_open = np.clip(gripper_open, 0.0, 1.0)
        self.data.qpos[self._gripper_qpos] = self._gripper_closed + fraction_open * (
            self._gripper_open - self._gripper_closed
        )
        mujoco.mj_kinematics(self.model, self.data)
        # mj_jac reads the subtree centers of mass that mj_comPos computes; without it the Jacobian is wrong.
        mujoco.mj_comPos(self.model, self.data)

    def _require_grasp_frame(self) -> None:
        if self.spec.grasp_frame is None:
            raise ValueError(f"{self.spec.name} has no grasp frame; it can only be posed from joint angles")

    def grasp_pose(
        self, joints: at.Float[np.ndarray, " j"]
    ) -> tuple[at.Float[np.ndarray, " 3"], at.Float[np.ndarray, "3 3"]]:
        """Grasp point and gripper axes (columns approach, jaw, up) in the base frame."""
        self._require_grasp_frame()
        self._set_joints(joints)
        flange_rotation = self.data.xmat[self._flange_body_id].reshape(3, 3).copy()
        position = self.data.xpos[self._flange_body_id] + flange_rotation @ self._grasp_point_in_flange
        return position, flange_rotation @ self._axes_in_flange

    def _solve_one(
        self,
        position: at.Float[np.ndarray, " 3"],
        axes: at.Float[np.ndarray, "3 3"],
        seed: at.Float[np.ndarray, " j"],
        *,
        iterations: int = 200,
        damping: float = 1e-3,
        posture_gain: float = 0.05,
        rotation_weight: float = 0.2,
    ) -> tuple[at.Float[np.ndarray, " j"], float, float]:
        """Damped least squares from `seed`, with a pull toward `seed` so redundant joints do not wander.

        Returns the joints and their grasp-point distance (m) and gripper-axes angle (deg) from the target.
        """
        target_flange_rotation = axes @ self._axes_in_flange.T
        joints = seed.copy()
        position_jacobian = np.zeros((3, self.model.nv))
        rotation_jacobian = np.zeros((3, self.model.nv))
        for _ in range(iterations):
            self._set_joints(joints)
            flange_rotation = self.data.xmat[self._flange_body_id].reshape(3, 3)
            grasp_point = self.data.xpos[self._flange_body_id] + flange_rotation @ self._grasp_point_in_flange
            position_error = position - grasp_point
            rotation_error = target_flange_rotation @ flange_rotation.T
            rotation_error_vector = 0.5 * np.array(
                (
                    rotation_error[2, 1] - rotation_error[1, 2],
                    rotation_error[0, 2] - rotation_error[2, 0],
                    rotation_error[1, 0] - rotation_error[0, 1],
                )
            )
            if np.linalg.norm(position_error) < 1e-4 and np.linalg.norm(rotation_error_vector) < 1e-3:
                break
            mujoco.mj_jac(
                self.model, self.data, position_jacobian, rotation_jacobian, grasp_point, self._flange_body_id
            )
            jacobian = np.concatenate(
                [position_jacobian[:, self._arm_dofs], rotation_weight * rotation_jacobian[:, self._arm_dofs]]
            )
            error = np.concatenate([position_error, rotation_weight * rotation_error_vector])
            normal_matrix = jacobian.T @ jacobian + damping * np.eye(self.num_arm_joints)
            task_step = np.linalg.solve(normal_matrix, jacobian.T @ error)
            # The pull toward the seed acts only in the Jacobian's null space, so it moves redundant joints without
            # leaving a residual in the grasp pose.
            null_space = np.eye(self.num_arm_joints) - np.linalg.solve(normal_matrix, jacobian.T @ jacobian)
            step = task_step - posture_gain * null_space @ (joints - seed)
            joints = np.clip(joints + np.clip(step, -0.2, 0.2), self.lower, self.upper)
        reached_position, reached_axes = self.grasp_pose(joints)
        cosine = np.clip((np.trace(reached_axes.T @ axes) - 1) / 2, -1.0, 1.0)
        return joints, float(np.linalg.norm(reached_position - position)), float(np.degrees(np.arccos(cosine)))

    def solve_from_scratch(
        self, position: at.Float[np.ndarray, " 3"], axes: at.Float[np.ndarray, "3 3"], *, num_random_seeds: int = 40
    ) -> at.Float[np.ndarray, " j"]:
        """Joints for one pose from `home` and `num_random_seeds` random starts: the solution closest to home among
        those within 1 mm and 0.5 degrees of the pose, else the closest fit."""
        self._require_grasp_frame()
        rng = np.random.default_rng(0)
        seeds = [self.home] + [
            rng.uniform(np.maximum(self.lower, -np.pi), np.minimum(self.upper, np.pi)) for _ in range(num_random_seeds)
        ]
        solutions = [self._solve_one(position, axes, seed, posture_gain=0.0) for seed in seeds]
        converged = [
            joints
            for joints, position_residual, rotation_residual in solutions
            if position_residual < 1e-3 and rotation_residual < 0.5
        ]
        if converged:
            return min(converged, key=lambda joints: float(np.sum((joints - self.home) ** 2)))
        closest, _, _ = min(solutions, key=lambda solution: solution[1] + 0.001 * solution[2])
        return closest

    def solve_ik(
        self,
        positions: at.Float[np.ndarray, "t 3"],
        axes: at.Float[np.ndarray, "t 3 3"],
        *,
        seed: at.Float[np.ndarray, " j"] | None = None,
        per_step_seeds: at.Float[np.ndarray, "t j"] | None = None,
    ) -> IkSolution:
        """Joints that reach each step's grasp point and gripper axes (columns approach, jaw, up) in the base frame.

        Each step starts from the previous step's solution (the first from `seed`, or from a search when it is None),
        or from `per_step_seeds[t]` when given (then `seed` is unused). Seeding a predicted trajectory from the ground
        truth's joints at each step keeps redundant arms on the ground truth's elbow branch, so a drawn difference is a
        difference in pose rather than in IK branch.
        """
        self._require_grasp_frame()
        if per_step_seeds is not None:
            previous = per_step_seeds[0]
        else:
            previous = self.solve_from_scratch(positions[0], axes[0]) if seed is None else seed
        joints, position_residuals, rotation_residuals = [], [], []
        for step, (position, step_axes) in enumerate(zip(positions, axes, strict=True)):
            step_seed = per_step_seeds[step] if per_step_seeds is not None else previous
            previous, position_residual, rotation_residual = self._solve_one(position, step_axes, step_seed)
            joints.append(previous)
            position_residuals.append(position_residual)
            rotation_residuals.append(rotation_residual)
        return IkSolution(np.array(joints), np.array(position_residuals), np.array(rotation_residuals))

    def geom_transforms(
        self, joints: at.Float[np.ndarray, " j"], gripper_open: float = 1.0
    ) -> at.Float[np.ndarray, "g 3 4"]:
        """Transforms (rotation | translation) of the visual geoms (`visual_geoms` order) in the base frame."""
        self._set_joints(joints, gripper_open)
        rotations = self.data.geom_xmat[self.visual_geoms].reshape(len(self.visual_geoms), 3, 3)
        return np.concatenate([rotations, self.data.geom_xpos[self.visual_geoms][:, :, None]], axis=-1)

    def track(
        self,
        joints: at.Float[np.ndarray, "t j"],
        gripper_open: at.Float[np.ndarray, " t"],
        base_transform: at.Float[np.ndarray, "4 4"],
    ) -> at.Float[np.ndarray, "t g 3 4"]:
        """Visual-geom transforms (`geom_transforms`) per step, in the scene frame that `base_transform` places the
        arm's base frame in."""
        if joints.shape != (len(gripper_open), self.num_arm_joints):
            raise ValueError(f"joints {joints.shape} for {len(gripper_open)} gripper values")
        base_rotation, base_translation = base_transform[:3, :3], base_transform[:3, 3]
        scene_transforms = []
        for step_joints, step_gripper in zip(joints, gripper_open, strict=True):
            transforms_in_base = self.geom_transforms(step_joints, float(step_gripper))
            rotations = base_rotation @ transforms_in_base[:, :, :3]
            translations = transforms_in_base[:, :, 3] @ base_rotation.T + base_translation
            scene_transforms.append(np.concatenate([rotations, translations[:, :, None]], axis=-1))
        return np.array(scene_transforms)

    def visual_meshes(self, *, decimation_cell_m: float | None = 0.006) -> list[VisualMesh]:
        """The visual meshes in their geom frames, in `geom_transforms` order, decimated on a `decimation_cell_m` (m)
        grid when given."""
        home_transforms = self.geom_transforms(self.home, 1.0)
        meshes = []
        for index, geom in enumerate(self.visual_geoms):
            mesh = self.model.geom_dataid[geom]
            vertex_start, vertex_count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            face_start, face_count = self.model.mesh_faceadr[mesh], self.model.mesh_facenum[mesh]
            vertices = self.model.mesh_vert[vertex_start : vertex_start + vertex_count].astype(np.float64)
            faces = self.model.mesh_face[face_start : face_start + face_count].copy()
            if decimation_cell_m is not None:
                vertices, faces = decimate(vertices, faces, decimation_cell_m)
            body_name = self.model.body(self.model.geom_bodyid[geom]).name
            if self.spec.grasp_frame is not None and body_name in self.spec.grasp_frame.stretched_finger_bodies:
                vertices = self._stretch_to_grasp_point(vertices, home_transforms[index])
            material = self.model.geom_matid[geom]
            rgb = self.model.mat_rgba[material, :3] if material >= 0 else self.model.geom_rgba[geom, :3]
            meshes.append(VisualMesh(vertices=vertices, faces=faces, rgb=np.array(rgb)))
        return meshes

    def _stretch_to_grasp_point(
        self, vertices: at.Float[np.ndarray, "v 3"], rest_transform: at.Float[np.ndarray, "3 4"]
    ) -> at.Float[np.ndarray, "v 3"]:
        """Lengthen a finger mesh (in its geom frame, which `rest_transform` places in the base frame at home) along
        the approach axis, linearly from its root, so its tip reaches the grasp point."""
        grasp_point, axes = self.grasp_pose(self.home)
        approach = axes[:, 0]
        base_vertices = vertices @ rest_transform[:, :3].T + rest_transform[:, 3]
        along_approach = base_vertices @ approach
        low, high = along_approach.min(), along_approach.max()
        stretch = (grasp_point @ approach - high) * np.clip((along_approach - low) / (high - low), 0.0, 1.0)
        return vertices + stretch[:, None] * (rest_transform[:, :3].T @ approach)


def decimate(
    vertices: at.Float[np.ndarray, "v 3"], faces: at.Int[np.ndarray, "f 3"], cell_m: float
) -> tuple[at.Float[np.ndarray, "c 3"], at.Int[np.ndarray, "k 3"]]:
    """Vertex-clustering decimation: merge the vertices in each `cell_m` grid cell into their mean, and drop faces
    that collapse or duplicate another."""
    cells = np.floor(vertices / cell_m).astype(np.int64)
    _, cluster, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    cluster = cluster.reshape(len(vertices))
    merged = np.zeros((len(counts), 3))
    np.add.at(merged, cluster, vertices)
    merged /= counts[:, None]
    new_faces = cluster[faces]
    keep = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces = new_faces[keep]
    first_occurrences = np.unique(np.sort(new_faces, axis=1), axis=0, return_index=True)[1]
    return merged, new_faces[np.sort(first_occurrences)]


def axes_from_rot6d(rot6d: at.Float[np.ndarray, "*b 6"]) -> at.Float[np.ndarray, "*b 3 3"]:
    """The rotation matrices of 6D rotations `(r00, r10, r20, r01, r11, r21)`, recovered by Gram-Schmidt."""
    first = rot6d[..., 0:3] / np.linalg.norm(rot6d[..., 0:3], axis=-1, keepdims=True)
    second = rot6d[..., 3:6] - np.sum(first * rot6d[..., 3:6], axis=-1, keepdims=True) * first
    second = second / np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def base_transform(
    translation: Sequence[float], rotation: at.Float[np.ndarray, "3 3"] | None = None
) -> at.Float[np.ndarray, "4 4"]:
    """The rigid transform with `translation` (m) and `rotation` (identity by default), e.g. an arm's base placement."""
    transform = np.eye(4)
    transform[:3, 3] = translation
    if rotation is not None:
        transform[:3, :3] = rotation
    return transform
