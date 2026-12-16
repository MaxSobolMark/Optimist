"""The YAM request format and its input transforms: what a YAM client sends a server, and how a sample becomes the
model's inputs on both sides of the wire.

The keys of a request and of its history segments, the expert-history contract a server publishes
(`expert_history_serving_contract`) and the transforms that check a request against it (`ValidateHistoryRequest`) and
turn it into model inputs (`YamMotInputs`, `YamActionHistoryInputs`, `YamJointChunkReference`). The training data
factories build the same transforms, so a sample and a served request reach the model alike; serving's own steps live
in `yam_policy`.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import types
from typing import Any

import numpy as np

from optimist_core import array_typing as at
from optimist_core import model_data_spec as _model_data_spec
from optimist_core import transforms
from optimist_core import unified_state_action_spaces as _unified_spaces
from optimist_core import video_observation as _video_observation
from optimist_core import yam_kinematics as _yam_kinematics

YAM_JOINT_DIM = 14


# A MoT request's state, and every row of its state and action history, is the 16D bimanual gripper pose of
# `yam_kinematics.joints_to_bimanual_eef` (per arm, left first: the grasp point's position in metres in the rig frame,
# the left arm's base_link; the xyzw quaternion of the gripper's (approach, jaw, up) axes; and the gripper opening),
# which the client computes under its own rig's calibration. Servers publish the inputs they read under
# `STATE_INPUTS_METADATA_KEY`.
BIMANUAL_EEF_POSE_DIM = _yam_kinematics.YAM_EEF_DIM


REQUEST_JOINTS_KEY = "observation/joints"


# The batch key of the measured joints a joint server's deltas are relative to, from the input transforms to the
# output transform that adds them back (`transforms.InverseChunkWiseDeltaActions.reference_key`).
CHUNK_DELTA_REFERENCE_KEY = "chunk_delta_reference"


# A request for experts that read a UMI state history carries the gripper poses of the past ticks, one row per lag,
# and the lags those rows were taken at.
STATE_HISTORY_KEY = "observation/state_history"
STATE_HISTORY_LAG_SECONDS_KEY = "observation/state_history_lag_seconds"
# A request with a state history also carries, per lag, whether it reaches before the start of the history the client
# holds.
STATE_HISTORY_IS_PAD_KEY = "observation/state_history_is_pad"


# molmo_yam's stored camera resolution (height, width). It is the YAM-embodiment dataset in the
# arms-only cotraining mix that ships per-camera videos, so its frames are the closest analogue to
# what this rig produces, and its resolution is the one a live capture should be reduced through.
MOLMO_YAM_SOURCE_FRAME_SIZE = (360, 640)

# A request's action history, oldest first: for each history step `k = -history_steps - 1 .. -2` on the model's
# action grid, the 16D gripper poses reached at step `k + 1` and commanded at step `k` (training builds chunk step `k`
# from these), and whether step `k` comes before the episode start.
ACTION_HISTORY_REACHED_POSES_KEY = "observation/action_history/reached_poses"
ACTION_HISTORY_COMMANDED_POSES_KEY = "observation/action_history/commanded_poses"
ACTION_HISTORY_IS_PAD_KEY = "observation/action_history/is_pad"
# The seconds between two steps of the action history, which the request echoes so a client built for another action
# rate fails instead of feeding mis-timed history.
ACTION_HISTORY_STEP_SECONDS_KEY = "observation/action_history/step_seconds"

# A request that carries an expert history names the version of the served model's `expert_history_contract` it was
# built for, and `ValidateHistoryRequest` consumes the key before any other transform reads the request. Version 2 rows
# are gripper poses; version 1 rows were joints.
EXPERT_HISTORY_CONTRACT_VERSION = 2
EXPERT_HISTORY_CONTRACT_VERSION_KEY = "observation/expert_history_contract_version"
# How far a request's echo of a history timing (an action step, the lags of the state rows) may be from the served
# model's before the request is refused. A client checks its own timing against the same bound at start-up, so a
# run it accepts is a run the server accepts.
HISTORY_ECHO_ATOL_S = 1e-9


@dataclasses.dataclass(frozen=True)
class HistorySegmentKeys:
    """The request keys of one kind of expert-history segment: the keys of its rows, the echo of its timing and its
    padding mask."""

    rows: tuple[str, ...]
    echo_key: str
    is_pad_key: str


# The keys each kind of segment travels under, which the server publishes in its contract, a client builds its history
# under and the server's request check reads and refuses a request without. The action rows are always oldest first.
HISTORY_SEGMENT_KEYS: Mapping[str, HistorySegmentKeys] = types.MappingProxyType(
    {
        "action": HistorySegmentKeys(
            rows=(ACTION_HISTORY_REACHED_POSES_KEY, ACTION_HISTORY_COMMANDED_POSES_KEY),
            echo_key=ACTION_HISTORY_STEP_SECONDS_KEY,
            is_pad_key=ACTION_HISTORY_IS_PAD_KEY,
        ),
        "state": HistorySegmentKeys(
            rows=(STATE_HISTORY_KEY,), echo_key=STATE_HISTORY_LAG_SECONDS_KEY, is_pad_key=STATE_HISTORY_IS_PAD_KEY
        ),
    }
)
ACTION_HISTORY_ROW_ORDER = "oldest_first"


def expert_history_serving_contract(
    model: _model_data_spec.ModelDataSpec, *, commanded_action_groups: Sequence[str]
) -> dict[str, Any]:
    """The `expert_history_contract` a server publishes for `model`, which `ValidateHistoryRequest` enforces.

    `commanded_action_groups` are the unified action groups the served data config's action-history rows take from
    the commanded actions (`YamMotInferenceDataConfig.commanded_action_groups`).

    `{"version": EXPERT_HISTORY_CONTRACT_VERSION, "segments": [...]}` holds one segment per kind of history the flow
    expert reads, the action history first and the state history second, and no segment for a model that reads none.
    A segment names the request keys that carry its rows (`rows`), its echo (`echo_key`) and its padding mask
    (`is_pad_key`):

    - action: `steps`, the `step_seconds` between two steps (one over the backbone's action steps per second),
      `row_order` and the `commanded_action_groups` its rows were built with. The echo is that step.
    - state: `row_seconds_before_now`, the lag of each row in row order, the `row_order` itself, and the `sampler`
      a client reads its recorded ticks with. The echo is the lag of each row.

    The values are lists, strings and numbers only, so the contract survives the wire unchanged.
    """
    history = model.expert_history
    segments: list[dict[str, Any]] = []
    if history.action is not None:
        segments.append(
            {
                "kind": "action",
                "steps": history.action.steps,
                "step_seconds": 1.0 / model.backbone.action_steps_per_second,
                "row_order": ACTION_HISTORY_ROW_ORDER,
                "rows": list(HISTORY_SEGMENT_KEYS["action"].rows),
                "commanded_action_groups": list(commanded_action_groups),
                "echo_key": HISTORY_SEGMENT_KEYS["action"].echo_key,
                "is_pad_key": HISTORY_SEGMENT_KEYS["action"].is_pad_key,
            }
        )
    if history.state is not None:
        layout = history.state.layout
        segments.append(
            {
                "kind": "state",
                "row_seconds_before_now": list(layout.row_lags),
                "row_order": layout.row_order,
                "sampler": layout.sampler,
                "rows": list(HISTORY_SEGMENT_KEYS["state"].rows),
                "echo_key": HISTORY_SEGMENT_KEYS["state"].echo_key,
                "is_pad_key": HISTORY_SEGMENT_KEYS["state"].is_pad_key,
            }
        )
    return {"version": EXPERT_HISTORY_CONTRACT_VERSION, "segments": segments}


def _check_state_history_lags(request_lags: Any, expected_lags: Sequence[float]) -> None:
    """Raise unless a request's state-history lags equal the served model's within `HISTORY_ECHO_ATOL_S`."""
    expected = np.asarray(expected_lags, dtype=np.float64)
    request = np.asarray(request_lags, dtype=np.float64)
    if request.shape != expected.shape or not np.allclose(request, expected, rtol=0, atol=HISTORY_ECHO_ATOL_S):
        raise ValueError(
            f"The request's state history was taken at lags {request.tolist()}, not the served model's "
            f"{expected.tolist()}."
        )


@dataclasses.dataclass(frozen=True)
class YamJointChunkReference(transforms.DataTransformFn):
    """Move the request's measured joints (`REQUEST_JOINTS_KEY`, 14D in `YAM_JOINT_DIM` order: per arm six joint
    angles in radians, then the gripper in [0, 1]) to `CHUNK_DELTA_REFERENCE_KEY`, where the output transform adds the
    predicted joint deltas back onto them. These are the raw joints the deltas were taken against in training (the
    dataset's `observation.state`), not the gripper poses the model reads as its state."""

    joints_key: str = REQUEST_JOINTS_KEY

    def __call__(self, data: dict) -> dict:
        if self.joints_key not in data:
            raise ValueError(
                f"The served experts output joint deltas against the measured joints, so the request must carry them "
                f"under {self.joints_key!r}. Available keys: {sorted(data)}"
            )
        data = dict(data)
        joints = np.asarray(data.pop(self.joints_key), dtype=np.float32)
        if joints.shape != (YAM_JOINT_DIM,):
            raise ValueError(f"{self.joints_key!r} must be the {YAM_JOINT_DIM}D joints, got shape {joints.shape}.")
        if not np.all(np.isfinite(joints)):
            raise ValueError(f"{self.joints_key!r} has non-finite joints: {joints}.")
        data[CHUNK_DELTA_REFERENCE_KEY] = joints
        return data


@dataclasses.dataclass(frozen=True)
class ValidateHistoryRequest(transforms.DataTransformFn):
    """Check a request's expert history against the served model's `contract` before any transform reads it.

    It is the first input transform. It pops `EXPERT_HISTORY_CONTRACT_VERSION_KEY` exactly once, so no later transform
    sees it, and then:

    - A model that reads no history ignores the key and the rest of the request.
    - A model that reads any history refuses a request without the key, and one whose version is not the contract's.
    - With the right version, every segment's echo, rows and padding mask must be present and well formed, and
      the keys of a kind the model does not read must be absent. The action echo is consumed here; the later
      transforms keep their own shape checks.

    YAM requests use the default `row_width` of 16 for each bimanual gripper pose.
    """

    contract: Mapping[str, Any]
    row_width: int = BIMANUAL_EEF_POSE_DIM

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        carries_version = EXPERT_HISTORY_CONTRACT_VERSION_KEY in data
        version = data.pop(EXPERT_HISTORY_CONTRACT_VERSION_KEY, None)
        segments = {segment["kind"]: segment for segment in self.contract["segments"]}
        if not segments:
            return data
        if not carries_version:
            raise ValueError(
                f"The served model reads an expert history ({sorted(segments)}), so the request must carry "
                f"{EXPERT_HISTORY_CONTRACT_VERSION_KEY!r}={self.contract['version']} and the keys its history "
                f"segments name. Available keys: {sorted(data)}"
            )
        expected_version = self.contract["version"]
        if (
            np.ndim(version) != 0
            or not np.issubdtype(np.asarray(version).dtype, np.integer)
            or int(version) != expected_version
        ):
            raise ValueError(
                f"The request was built for expert history contract version {version!r}, but the served model's is "
                f"{expected_version}."
            )
        for kind, keys in HISTORY_SEGMENT_KEYS.items():
            if kind in segments:
                continue
            present = [key for key in (*keys.rows, keys.is_pad_key, keys.echo_key) if key in data]
            if present:
                raise ValueError(f"The request carries {present}, but the served model reads no {kind} history.")
        if "action" in segments:
            self._check_action_segment(data, segments["action"])
        if "state" in segments:
            self._check_state_segment(data, segments["state"])
        return data

    def _check_rows(self, data: dict, segment: Mapping[str, Any], num_rows: int) -> None:
        for key in segment["rows"]:
            if key not in data:
                raise ValueError(f"The request must carry {key!r} for its {segment['kind']} history.")
            rows = np.asarray(data[key])
            expected_shape = (num_rows, self.row_width)
            if rows.shape != expected_shape or not np.issubdtype(rows.dtype, np.floating):
                raise ValueError(
                    f"{key!r} must be float rows of shape {expected_shape}, got {rows.dtype} {rows.shape}."
                )
            if not np.all(np.isfinite(rows)):
                raise ValueError(f"{key!r} has non-finite values.")
        is_pad_key = segment["is_pad_key"]
        if is_pad_key not in data:
            raise ValueError(f"The request must carry {is_pad_key!r} for its {segment['kind']} history.")
        is_pad = np.asarray(data[is_pad_key])
        if is_pad.shape != (num_rows,) or is_pad.dtype != np.bool_:
            raise ValueError(f"{is_pad_key!r} must be {num_rows} booleans, got {is_pad.dtype} {is_pad.shape}.")

    def _check_action_segment(self, data: dict, segment: Mapping[str, Any]) -> None:
        echo_key = segment["echo_key"]
        if echo_key not in data:
            raise ValueError(f"The request must carry {echo_key!r}, the seconds between its action history steps.")
        echo = np.asarray(data.pop(echo_key))
        is_real = np.issubdtype(echo.dtype, np.integer) or np.issubdtype(echo.dtype, np.floating)
        if echo.shape != () or not is_real or not np.isfinite(echo):
            raise ValueError(
                f"{echo_key!r} must be a finite number of seconds, got {echo.dtype} of shape {echo.shape}: {echo}."
            )
        if abs(float(echo) - segment["step_seconds"]) > HISTORY_ECHO_ATOL_S:
            raise ValueError(
                f"The request's action history steps are {float(echo)} s apart, not the served model's "
                f"{segment['step_seconds']} s."
            )
        self._check_rows(data, segment, segment["steps"])

    def _check_state_segment(self, data: dict, segment: Mapping[str, Any]) -> None:
        echo_key = segment["echo_key"]
        expected_lags = segment["row_seconds_before_now"]
        if echo_key not in data:
            raise ValueError(f"The request must carry {echo_key!r}, the lags its state history was taken at.")
        _check_state_history_lags(data[echo_key], expected_lags)
        self._check_rows(data, segment, len(expected_lags))


@dataclasses.dataclass(frozen=True)
class YamActionHistoryInputs(transforms.DataTransformFn):
    """Build the absolute unified `action_history` from a request's gripper-pose history, as the loader builds it.

    `chunk_mapping` (the training loader's achieved-action mapping) takes the reached pose from the reached row and,
    when it reads commanded groups, those groups from the commanded row; the padding mask passes through as
    `action_history_is_pad`. `ChunkWiseDeltaActions` later makes the rows relative to the current state, like the
    chunk ahead.
    """

    num_steps: int
    chunk_mapping: _unified_spaces.ActionSpaceMapping

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        reached = np.asarray(data.pop(ACTION_HISTORY_REACHED_POSES_KEY), dtype=np.float32)
        commanded = np.asarray(data.pop(ACTION_HISTORY_COMMANDED_POSES_KEY), dtype=np.float32)
        is_pad = np.asarray(data.pop(ACTION_HISTORY_IS_PAD_KEY))
        expected_shape = (self.num_steps, BIMANUAL_EEF_POSE_DIM)
        if reached.shape != expected_shape or commanded.shape != expected_shape:
            raise ValueError(
                f"The served model reads {self.num_steps} history steps of {BIMANUAL_EEF_POSE_DIM}D gripper poses, got "
                f"reached {reached.shape} and commanded {commanded.shape}."
            )
        if is_pad.shape != (self.num_steps,) or is_pad.dtype != np.bool_:
            raise ValueError(
                f"The history padding must be {self.num_steps} booleans, got {is_pad.shape} {is_pad.dtype}."
            )

        # Without commanded groups, the chunk mapping reads the reached pose alone, as the loader does.
        source_rows = reached
        if self.chunk_mapping.source_spec.total_dim == 2 * BIMANUAL_EEF_POSE_DIM:
            source_rows = np.concatenate([reached, commanded], axis=-1)
        if self.chunk_mapping.source_spec.total_dim != source_rows.shape[-1]:
            raise ValueError(
                f"The chunk mapping reads {self.chunk_mapping.source_spec.total_dim}D rows, but YAM history steps give "
                f"{source_rows.shape[-1]}D (reached pose, then the commanded pose when it has commanded groups)."
            )
        data["action_history"] = self.chunk_mapping.apply_mapping_np(source_rows).astype(np.float32)
        data["action_history_is_pad"] = is_pad
        return data


@dataclasses.dataclass(frozen=True)
class YamMotInputs(transforms.DataTransformFn):
    """Convert a live YAM observation into the joint video+action (MoT) batch format.

    Emits:
      - "observation_video": `[3, 1, composite_height, composite_width]` float32 in [-1, 1] — the
        three-camera composite, tiled exactly as `lerobot_composite_video.compose_image_view` tiles it.
      - "observation_history_video": `[3, T, composite_height, composite_width]`, when the request
        includes history: one composite per past frame, oldest first,
        all strictly before the current one. Built exactly like "observation_video", so a video
        stage that conditions on the recent past sees the same pixels it would have seen live.
      - "state": 16D float32 unified bimanual state, the config's state mapping applied to the request's 16D
        gripper poses. Normalization happens downstream, as in training.
      - "state_history": `[len(state_history_lag_seconds), 16]` float32, when the served model reads a state
        history: row `j` is the unified state `state_history_lag_seconds[j]` seconds before "state", reached by the
        same mapping. The request carries the `[lags, 16]` gripper poses under `state_history_key` and the lags they
        were taken at under `state_history_lag_seconds_key`, which must equal
        `state_history_lag_seconds`, so a client built for other lags fails instead of feeding mis-timed history.
        A request with a history is refused when `state_history_lag_seconds` is None, and one without is refused
        when it is set.
      - "state_history_is_pad": `[len(state_history_lag_seconds)]` bool, when the served model reads a state history:
        entry `j` is True where lag `j` reaches before the start of the history the client holds, so its row repeats
        the first sample. It comes in the request under `state_history_is_pad_key`, which is required exactly when
        `state_history_lag_seconds` is set.
      - "prompt": passed through for the text-embedding lookup.

    The request's state and state-history rows are `BIMANUAL_EEF_POSE_DIM` gripper poses in the
    `yam_kinematics.joints_to_bimanual_eef` layout, computed by the client under its own rig's calibration; a state of
    any other shape (14D joints, say) is refused.

    Requests may instead carry a uint8 RGB frame under `composite_key` and optional past frames
    under `history_composite_key`, as produced by `build_composited_observation`. These must match
    the configured composite dimensions and are normalized without resizing; their tile layout and
    any camera crop are the client's responsibility and cannot be checked here. Per-camera frames are
    composited uncropped. Composite and per-camera keys cannot be mixed.
    """

    composite_height: int
    composite_width: int

    # Maps the request's 16D bimanual gripper poses onto the model's unified state space. Must be the served config's
    # `unified_state_mapping`.
    state_mapping: _unified_spaces.ActionSpaceMapping

    # Resolution each camera is reduced to before compositing. molmo_yam (the YAM-embodiment dataset
    # in the arms-only cotraining mix) stores 640x360 video, and its pose-capture converter also
    # writes 640x360 via ffmpeg bilinear scaling, so every composite the model trained on was tiled
    # from that resolution. A live 1920x1080 frame composited straight into a tile is resampled far
    # harder than any training composite and aliases where the training pixels do not; reducing
    # through the stored resolution first reproduces that history.
    # `None` composites from native pixels instead.
    source_frame_size: tuple[int, int] | None = MOLMO_YAM_SOURCE_FRAME_SIZE

    # How the top, left-wrist and right-wrist cameras tile the composite built from per-camera frames.
    # Must be the layout of the served model's training views.
    tile_layout: _video_observation.TileLayout = "fastwam"

    state_key: str = "observation/state"
    top_image_key: str = "observation/base_0_rgb"
    left_wrist_image_key: str = "observation/left_wrist_0_rgb"
    right_wrist_image_key: str = "observation/right_wrist_0_rgb"
    top_history_key: str = "observation/history/base_0_rgb"
    left_wrist_history_key: str = "observation/history/left_wrist_0_rgb"
    right_wrist_history_key: str = "observation/history/right_wrist_0_rgb"
    composite_key: str = "observation/composite_rgb"
    history_composite_key: str = "observation/history/composite_rgb"

    # The lags (seconds before the request's state, in the row order of the served model's `StateHistoryLayout`) of the
    # state history the served model reads, or None when it reads none.
    state_history_lag_seconds: tuple[float, ...] | None = None
    state_history_key: str = STATE_HISTORY_KEY
    state_history_lag_seconds_key: str = STATE_HISTORY_LAG_SECONDS_KEY
    state_history_is_pad_key: str = STATE_HISTORY_IS_PAD_KEY

    def _state_history(self, data: dict) -> at.Float[np.ndarray, "lags 16"] | None:
        """The unified state history of the request, or None when the served model reads none."""
        present = [key for key in (self.state_history_key, self.state_history_lag_seconds_key) if key in data]
        if self.state_history_lag_seconds is None:
            if present:
                raise ValueError(f"The request carries {present}, but the served model reads no state history.")
            return None
        missing = [key for key in (self.state_history_key, self.state_history_lag_seconds_key) if key not in data]
        if missing:
            raise ValueError(
                f"The served model reads a state history at lags {list(self.state_history_lag_seconds)}, so the "
                f"request must carry {missing}. Available keys: {sorted(data)}"
            )
        _check_state_history_lags(data[self.state_history_lag_seconds_key], self.state_history_lag_seconds)
        history = np.asarray(data[self.state_history_key], dtype=np.float32)
        expected_shape = (len(self.state_history_lag_seconds), BIMANUAL_EEF_POSE_DIM)
        if history.shape != expected_shape:
            raise ValueError(
                f"{self.state_history_key!r} must hold gripper poses of shape {expected_shape}, got {history.shape}."
            )
        if not np.all(np.isfinite(history)):
            raise ValueError(f"{self.state_history_key!r} has non-finite poses.")
        return self.state_mapping.apply_mapping_np(history).astype(np.float32)

    def _state_history_is_pad(self, data: dict) -> at.Bool[np.ndarray, " lags"] | None:
        """The request's mask of history lags before the start of the client's history, or None when none is read."""
        if self.state_history_lag_seconds is None:
            if self.state_history_is_pad_key in data:
                raise ValueError(
                    f"The request carries {self.state_history_is_pad_key!r}, but the served model reads no state "
                    "history."
                )
            return None
        if self.state_history_is_pad_key not in data:
            raise ValueError(
                f"The served model reads a state history, so the request must carry its pad mask, "
                f"{self.state_history_is_pad_key!r}. Available keys: {sorted(data)}"
            )
        is_pad = np.asarray(data[self.state_history_is_pad_key])
        expected_shape = (len(self.state_history_lag_seconds),)
        if is_pad.dtype != np.bool_ or is_pad.shape != expected_shape:
            raise ValueError(
                f"{self.state_history_is_pad_key!r} must be a bool array of shape {expected_shape}, got "
                f"{is_pad.dtype} {is_pad.shape}."
            )
        return is_pad

    def __call__(self, data: dict) -> dict:
        poses = np.asarray(data[self.state_key], dtype=np.float32)
        if poses.shape != (BIMANUAL_EEF_POSE_DIM,):
            raise ValueError(
                f"{self.state_key!r} must be the {BIMANUAL_EEF_POSE_DIM}D bimanual gripper pose "
                f"(`yam_kinematics.joints_to_bimanual_eef` under the client's rig calibration), got shape "
                f"{poses.shape}. Requests carry gripper poses, not joints."
            )
        if not np.all(np.isfinite(poses)):
            raise ValueError(f"{self.state_key!r} has non-finite poses: {poses}.")
        unified_state = self.state_mapping.apply_mapping_np(poses)
        state_history = self._state_history(data)
        state_history_is_pad = self._state_history_is_pad(data)
        image_keys = (self.top_image_key, self.left_wrist_image_key, self.right_wrist_image_key)
        history_keys = (self.top_history_key, self.left_wrist_history_key, self.right_wrist_history_key)
        if self.composite_key in data:
            per_camera_present = [key for key in (*image_keys, *history_keys) if key in data]
            if per_camera_present:
                raise ValueError(
                    f"A request carries either composites or per-camera frames, not both; got {self.composite_key!r} "
                    f"alongside {per_camera_present}."
                )
            return self._inputs_from_composites(data, unified_state, state_history, state_history_is_pad)
        if self.history_composite_key in data:
            raise ValueError(f"{self.history_composite_key!r} requires {self.composite_key!r} for the current frame.")

        def prepare_camera_frame(
            image_key: str, frame: at.UInt8[np.ndarray, "source_height source_width 3"]
        ) -> at.UInt8[np.ndarray, "image_height image_width 3"]:
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError(
                    f"Camera {image_key!r} must be an HxWx3 uint8 RGB frame, got {frame.shape} {frame.dtype}."
                )
            if self.source_frame_size is None:
                return frame
            return resize_frame(frame, *self.source_frame_size)

        def compose(
            top: at.UInt8[np.ndarray, "top_height top_width 3"],
            left_wrist: at.UInt8[np.ndarray, "left_height left_width 3"],
            right_wrist: at.UInt8[np.ndarray, "right_height right_width 3"],
        ) -> at.Float[np.ndarray, "3 1 composite_height composite_width"]:
            return _video_observation.compose_observation_video(
                prepare_camera_frame(self.top_image_key, top),
                prepare_camera_frame(self.left_wrist_image_key, left_wrist),
                prepare_camera_frame(self.right_wrist_image_key, right_wrist),
                composite_height=self.composite_height,
                composite_width=self.composite_width,
                tile_layout=self.tile_layout,
            )

        inputs = {
            **data,
            "state": unified_state,
            "observation_video": compose(*(np.asarray(data[image_key]) for image_key in image_keys)),
        }

        history_present = [history_key for history_key in history_keys if history_key in data]
        if history_present and len(history_present) != len(history_keys):
            raise ValueError(
                f"History frames must come for every camera or none; got {history_present}, expected {history_keys}."
            )
        if history_present:
            history_stacks = [np.asarray(data[history_key]) for history_key in history_keys]
            for history_key, stack in zip(history_keys, history_stacks, strict=True):
                if stack.ndim != 4 or stack.shape[3] != 3 or stack.dtype != np.uint8:
                    raise ValueError(
                        f"History camera {history_key!r} must be a TxHxWx3 uint8 RGB stack, got "
                        f"{stack.shape} {stack.dtype}."
                    )
            history_lengths = {stack.shape[0] for stack in history_stacks}
            if len(history_lengths) != 1:
                raise ValueError(
                    f"Every camera must carry the same number of history frames, got "
                    f"{[stack.shape[0] for stack in history_stacks]}."
                )
            (num_history_frames,) = history_lengths
            if num_history_frames < 1:
                raise ValueError("History stacks must hold at least one frame when present.")
            inputs["observation_history_video"] = np.concatenate(
                [compose(*(stack[index] for stack in history_stacks)) for index in range(num_history_frames)],
                axis=1,
            )

        if state_history is not None:
            inputs["state_history"] = state_history
        if state_history_is_pad is not None:
            inputs["state_history_is_pad"] = state_history_is_pad
        for key in (
            *image_keys,
            *history_keys,
            self.state_key,
            self.state_history_key,
            self.state_history_lag_seconds_key,
            self.state_history_is_pad_key,
        ):
            inputs.pop(key, None)
        return inputs

    def _inputs_from_composites(
        self,
        data: dict,
        unified_state: at.Float[np.ndarray, "16"],
        state_history: at.Float[np.ndarray, "lags 16"] | None,
        state_history_is_pad: at.Bool[np.ndarray, " lags"] | None,
    ) -> dict:
        expected_shape = (self.composite_height, self.composite_width, 3)
        composite = np.asarray(data[self.composite_key])
        if composite.shape != expected_shape or composite.dtype != np.uint8:
            raise ValueError(
                f"{self.composite_key!r} must be a uint8 frame of shape {expected_shape}, got "
                f"{composite.shape} {composite.dtype}."
            )
        inputs = {
            **data,
            "state": unified_state,
            "observation_video": _video_observation.observation_video_from_uint8_frames(composite[None]),
        }
        if self.history_composite_key in data:
            history = np.asarray(data[self.history_composite_key])
            if history.ndim != 4 or history.shape[1:] != expected_shape or history.dtype != np.uint8:
                raise ValueError(
                    f"{self.history_composite_key!r} must be a uint8 stack of shape (T, *{expected_shape}), got "
                    f"{history.shape} {history.dtype}."
                )
            if history.shape[0] < 1:
                raise ValueError("History composites must hold at least one frame when present.")
            inputs["observation_history_video"] = _video_observation.observation_video_from_uint8_frames(history)
        if state_history is not None:
            inputs["state_history"] = state_history
        if state_history_is_pad is not None:
            inputs["state_history_is_pad"] = state_history_is_pad
        for key in (
            self.composite_key,
            self.history_composite_key,
            self.state_key,
            self.state_history_key,
            self.state_history_lag_seconds_key,
            self.state_history_is_pad_key,
        ):
            inputs.pop(key, None)
        return inputs


# Defined beside the crops in `video_observation`, which processes without JAX (the planner console) can import.
resize_frame = _video_observation.resize_frame
