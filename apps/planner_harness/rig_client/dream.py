"""Dream Labs' Dream-1 as a baseline policy: the rig client's side of its bridge (`dream_bridge.py`).

A server whose metadata says `policy_backend: "dream"` is Dream-1 behind its bridge. It reads the task prompt alone (no
planner, checker or candidates), a window of whole camera frames and the arms' state, and answers 48 rows at 20 Hz, row
k the target for k rows after the observation; the bridge asks for asynchronous execution (`pacing.py`), as Dream's
own station runs it. Dream runs in one of two embodiments, picked per robot (`embodiment`):

- **natively**, on a robot whose arms Dream was trained on: a joint robot whose rig file names an arm model the bridge
  lists in `dream_embodiments` (the YAM). The request carries the measured joints, each arm's joints then its gripper
  opening (0 closed, 1 open) under Dream's own state keys, with the joints last commanded, where Dream joins its new
  chunk onto the running one (`native_commanded`); the answer is joint rows for both arms, which go to the arms as
  they are (`native_state`, `native_plan`), as Dream's own station for that robot does.
- **on any other arm** (`other_embodiment`): the request carries each gripper's pose in Dream's YAM world, the answer
  is gripper poses there, and the client turns them back into its own targets (`pose_state`, `pose_plan`). A rig whose
  frame is not Dream's (left base at the origin, the right one 0.75 m to its right) passes the shift between them.

Either way each request carries the frames of the last 1.6 s at Dream's 0.2 s spacing and the current one, every
frame whole as Dream's station sends it (`frame_offsets_s`, `jpeg`), and an episode key: a new key starts a new Dream
session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # JAX-based; the planner console imports the rig client's modules without JAX.
    from optimist_core import array_typing as at
    from optimist_core import bimanual_arms as _bimanual_arms

BACKEND = "dream"
# The metadata key under which a bridge lists the embodiments it runs Dream in: arm model names (a rig file's
# `arms.name`) for native runs, and `OTHER_EMBODIMENT`. A bridge that lists none runs Dream on other arms only.
EMBODIMENTS_METADATA_KEY = "dream_embodiments"
OTHER_EMBODIMENT = "other_embodiment"
# Dream's camera keys by the client's camera roles, and the size (width, height) and JPEG quality its station sends
# frames at (`policy_image_size`, resized with INTER_AREA).
CAMERA_KEYS = {"top": "video.overhead", "left_wrist": "video.wrist_l", "right_wrist": "video.wrist_r"}
FRAME_SIZE = (640, 360)
JPEG_QUALITY = 85
# Each request carries the frames of the last 1.6 s at Dream's 0.2 s spacing and the current one.
HISTORY_SECONDS = 1.6
HISTORY_FRAMES = 8
# Dream answers rows 1/20 s apart, row 0 the target for the observation's instant.
ACTION_HZ = 20.0
# Dream's YAM world: each arm's base frame (x forward, y to the arm's left, z up), the left base at the origin and the
# right one 0.75 m to its right.
RIGHT_BASE_M = np.array([0.0, -0.75, 0.0])
_BASES_M = {"left": np.zeros(3), "right": RIGHT_BASE_M}
# Dream's tool frame is the unified grasp frame turned 120 degrees about (1, 1, 1) (a relabelling of the axes): forward
# kinematics of the same YAM joints through the unified mapping and Dream's own IK URDF agree on position to 0.1 mm and
# differ in rotation by exactly this turn.
UNIFIED_TO_DREAM_ROTATION = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# The unified 16D state: left position, right position, left quaternion xyzw, right quaternion, left and right opening.
_UNIFIED_POSITION = {"left": slice(0, 3), "right": slice(3, 6)}
_UNIFIED_QUATERNION = {"left": slice(6, 10), "right": slice(10, 14)}
_UNIFIED_OPENING = {"left": 14, "right": 15}
_SIDES = ("left", "right")


def is_dream(metadata: dict) -> bool:
    return metadata.get("policy_backend") == BACKEND


def embodiment(metadata: dict, state_space: str, arms_name: str | None) -> str:
    """The embodiment Dream runs in for this robot: its arm model (`arms_name`, the rig file's `arms.name`) when it
    takes joint targets and the bridge runs Dream natively on those arms, else `OTHER_EMBODIMENT`."""
    offered = list(metadata.get(EMBODIMENTS_METADATA_KEY) or [OTHER_EMBODIMENT])
    if state_space == "joints" and arms_name is not None and arms_name in offered:
        return arms_name
    if OTHER_EMBODIMENT not in offered:
        raise ValueError(f"This Dream bridge runs Dream on {offered} only, and this robot ({state_space} targets, arms "
                         f"{arms_name!r}) is none of them.")  # fmt: skip
    return OTHER_EMBODIMENT


def frame_offsets_s() -> list[float]:
    """The offsets from now of the frames a request carries, oldest first: -1.6, -1.4, ..., -0.2 and 0."""
    spacing = HISTORY_SECONDS / HISTORY_FRAMES
    return [-HISTORY_SECONDS + index * spacing for index in range(HISTORY_FRAMES)] + [0.0]


def resized(frame_rgb: at.UInt8[np.ndarray, "h w 3"]) -> at.UInt8[np.ndarray, "fh fw 3"]:
    """A whole camera frame at the size Dream's station sends it."""
    import cv2

    return cv2.resize(np.ascontiguousarray(frame_rgb), FRAME_SIZE, interpolation=cv2.INTER_AREA)


def jpeg(frame_rgb: at.UInt8[np.ndarray, "h w 3"]) -> bytes:
    """A whole camera frame as Dream's station sends it: resized to 640x360, JPEG at quality 85."""
    import cv2

    small = resized(frame_rgb)
    ok, buffer = cv2.imencode(".jpg", np.ascontiguousarray(small[:, :, ::-1]),
                              [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])  # fmt: skip
    if not ok:
        raise ValueError(f"A frame of shape {small.shape} could not be JPEG-encoded.")
    return buffer.tobytes()


def request(frames: list[dict[str, np.ndarray]], frame_times_s: list[float], state: dict[str, np.ndarray],
            prompt: str, episode: str, embodiment_name: str,
            commanded: dict[str, np.ndarray] | None = None) -> dict:  # fmt: skip
    """A bridge request: the frames of `frame_offsets_s` (oldest first) at their times in the episode, which only
    increase within it (the bridge feeds Dream only frames newer than the last it fed), the arms' state in the
    embodiment's keys (`native_state` or `pose_state`), the prompt, the episode key, the embodiment and, natively, the
    joints last commanded (`native_commanded`)."""
    message = {
        "dream_frames": {key: [jpeg(frame_set[role]) for frame_set in frames] for role, key in CAMERA_KEYS.items()},
        "dream_frame_times": [float(time_s) for time_s in frame_times_s],
        "dream_state": state,
        "prompt": prompt,
        "dream_episode": episode,
        "dream_embodiment": embodiment_name,
    }
    if commanded is not None:
        message["dream_commanded"] = commanded
    return message


# =============================================================================
# Native: the arms' own joints


def _arm_spans(arms: _bimanual_arms.BimanualArms) -> dict[str, tuple[slice, int]]:
    """Each arm's joints and gripper in the arms' joint vector: the left arm's joints, its gripper, then the right's."""
    left_gripper, right_gripper = arms.gripper_indices
    return {"left": (slice(0, left_gripper), left_gripper), "right": (slice(left_gripper + 1, right_gripper),
                                                                       right_gripper)}  # fmt: skip


def native_state(joints: at.Float[np.ndarray, " j"], arms: _bimanual_arms.BimanualArms) -> dict[str, np.ndarray]:
    """The arms' measured joints under Dream's state keys: per side its arm joints (`state.<side>_arm`) and its
    gripper opening (`state.<side>_gripper`, 0 closed, 1 open)."""
    joints = np.asarray(joints, dtype=np.float32)
    if joints.shape != (arms.joint_dim,):
        raise ValueError(f"The arms take [{arms.joint_dim}] joint vectors, got {joints.shape}.")
    state = {}
    for side, (arm, gripper) in _arm_spans(arms).items():
        state[f"state.{side}_arm"] = joints[arm]
        state[f"state.{side}_gripper"] = joints[gripper : gripper + 1]
    return state


def native_commanded(commanded: at.Float[np.ndarray, " j"], arms: _bimanual_arms.BimanualArms) -> dict[str, np.ndarray]:
    """The arm joints last commanded (grippers left out), under the chunk keys Dream joins its next chunk onto."""
    commanded = np.asarray(commanded, dtype=np.float64)
    return {f"q_{side[0]}_chunk": commanded[arm] for side, (arm, _) in _arm_spans(arms).items()}


def native_plan(reply: dict, arms: _bimanual_arms.BimanualArms) -> at.Float[np.ndarray, "steps j"]:
    """The plan a native reply makes, as the arms' joint targets at `ACTION_HZ`: the reply's rows (`q_l_chunk`,
    `q_r_chunk`: each arm's joints then its gripper per row)."""
    chunks = {side: np.asarray(reply[f"q_{side[0]}_chunk"], dtype=np.float64) for side in _SIDES}
    spans = _arm_spans(arms)
    count = len(chunks["left"])
    rows = np.zeros((count, arms.joint_dim))
    for side, (arm, gripper) in spans.items():
        width = arm.stop - arm.start + 1
        if chunks[side].shape != (count, width):
            raise ValueError(f"Dream's {side} chunk is {chunks[side].shape}, expected [{count}, {width}].")
        rows[:, arm], rows[:, gripper] = chunks[side][:, :-1], chunks[side][:, -1]
    if not np.isfinite(rows).all():
        raise ValueError("Dream's answer contains nonfinite values.")
    return rows.astype(np.float32)


# =============================================================================
# Other embodiments: gripper poses in Dream's YAM world


def _rot6(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def _rot6_matrix(rot6: np.ndarray) -> np.ndarray:
    first, second = rot6[..., :3], rot6[..., 3:6]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    second = second - (first * second).sum(-1, keepdims=True) * first
    second = second / np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def pose_state(
    unified_state: at.Float[np.ndarray, " 16"], shift_m: at.Float[np.ndarray, " 3"]
) -> dict[str, np.ndarray]:
    """The arms as Dream's observation of another embodiment: per side the tool pose in that arm's base frame of
    Dream's YAM world (`state.<side>_eef_xyz`, `_eef_rot6`), the opening (0 closed, 1 open) under both names the
    checkpoint reads (`_gripper`, `_grip`), and zeros for the YAM joints it does not read. `shift_m` moves the rig's
    frame into Dream's YAM world, whose left arm base is the origin."""
    # scipy is imported here because the planner console imports this module, through `recording`, in an
    # environment without it.
    from scipy.spatial.transform import Rotation

    unified = np.asarray(unified_state, dtype=np.float64)
    observation = {}
    for side in _SIDES:
        position = unified[_UNIFIED_POSITION[side]] + np.asarray(shift_m, np.float64) - _BASES_M[side]
        rotation = Rotation.from_quat(unified[_UNIFIED_QUATERNION[side]]).as_matrix() @ UNIFIED_TO_DREAM_ROTATION
        opening = np.array([np.clip(unified[_UNIFIED_OPENING[side]], 0.0, 1.0)], dtype=np.float32)
        observation[f"state.{side}_arm"] = np.zeros(6, dtype=np.float32)
        observation[f"state.{side}_gripper"] = opening
        observation[f"state.{side}_grip"] = opening.copy()
        observation[f"state.{side}_eef_xyz"] = position.astype(np.float32)
        observation[f"state.{side}_eef_rot6"] = _rot6(rotation).astype(np.float32)
    return observation


def reply_poses(reply: dict) -> dict[str, dict[str, np.ndarray]]:
    """Each side's answered tool poses (`xyz` [n, 3], `rot6` [n, 6], `grip` [n]) from a reply's `per_key`
    (`action.<side>_eef_xyz`, `_eef_rot6`, `_grip`), one row per Dream step."""
    per_key = reply.get("per_key") or {}
    poses = {}
    for side in _SIDES:

        def part(name: str, width: int, side: str = side) -> np.ndarray:
            for key in (f"action.{side}_{name}", f"{side}_{name}"):
                for source in (per_key, reply):
                    if source.get(key) is not None:
                        return np.asarray(source[key], dtype=np.float64).reshape(-1, width)
            raise ValueError(f"Dream's reply has no {side} {name}: keys {sorted(per_key) or sorted(reply)}.")

        poses[side] = {"xyz": part("eef_xyz", 3), "rot6": part("eef_rot6", 6), "grip": part("grip", 1)[:, 0]}
    return poses


def pose_plan(reply: dict, shift_m: at.Float[np.ndarray, " 3"]) -> at.Float[np.ndarray, "steps 16"]:
    """The plan a pose reply makes, in the unified 16D state space at `ACTION_HZ`: the reply's rows, back from Dream's
    frames by the inverse of `pose_state`."""
    from scipy.spatial.transform import Rotation

    poses = reply_poses(reply)
    count = len(poses["left"]["xyz"])
    rows = np.zeros((count, 16))
    for side in _SIDES:
        rotation = _rot6_matrix(poses[side]["rot6"]) @ UNIFIED_TO_DREAM_ROTATION.T
        rows[:, _UNIFIED_POSITION[side]] = poses[side]["xyz"] + _BASES_M[side] - np.asarray(shift_m, np.float64)
        rows[:, _UNIFIED_QUATERNION[side]] = Rotation.from_matrix(rotation).as_quat()
        rows[:, _UNIFIED_OPENING[side]] = np.clip(poses[side]["grip"].reshape(count), 0.0, 1.0)
    if not np.isfinite(rows).all():
        raise ValueError("Dream's answer contains nonfinite values.")
    return rows.astype(np.float32)
