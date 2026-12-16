"""Read-only access to one dataset for state/action-space alignment comparison.

Each `DatasetAccessor` wraps one supported LeRobot dataset and serves whole-trajectory
data through the same dataset-level transforms used for training: native projection,
mapping into a selected unified state/action space, and dataset-specific pose or
gripper corrections. These transforms live in the LeRobot dataset classes and
`unified_state_action_spaces`. The comparison shows base-frame deltas and absolute gripper commands.

It constructs dataset classes directly rather than through `TrainConfig`, avoiding the
model imports pulled in by `optimist.training.config`. Dataset-specific projections,
camera layouts, and unified mappings live in the build tables below; callers may also
provide mapping corrections for interactive alignment experiments. `optimist_core.transforms`
is the one heavier import kept (a few seconds at startup): the chunk-wise delta has to be
the function training calls, not a copy of it that can drift out of step with the spec.

State is read in one bulk parquet read per episode (`read_episode_native` +
the unified mapping, applied here), so the per-frame `assemble_frame_at` cost is
paid only for the small displayed snippet's camera frames. Specs are resolved once
and truncated to a bounded set (one LeRobot handle is opened per spec, and AgiBot
has one spec per session-range leaf), keeping init cost predictable.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import logging
from typing import Literal

import numpy as np

import optimist_core.array_typing as at
import optimist_core.image_view_config as _image_view_config
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as _spaces
import optimist_core.yam_kinematics as _yam_kinematics
from optimist_data.abc_lerobot_dataset import discover_abc_specs
from optimist_data.agibot_beta_lerobot_dataset import AGIBOT_BETA_CAMERA_KEYS
from optimist_data.agibot_beta_lerobot_dataset import AgiBotBetaLeRobotDataset
from optimist_data.agibot_beta_lerobot_dataset import discover_agibot_beta_specs
from optimist_data.agibot_world_lerobot_dataset import AGIBOT_CAMERA_KEYS
from optimist_data.agibot_world_lerobot_dataset import AGIBOT_PARADIGMS
from optimist_data.agibot_world_lerobot_dataset import AgiBotWorldLeRobotDataset
from optimist_data.agibot_world_lerobot_dataset import discover_agibot_specs
import optimist_data.lerobot_rl_dataset as _lerobot_rl_dataset
from optimist_data.molmo_yam_lerobot_dataset import MOLMO_YAM_CAMERA_KEYS
from optimist_data.molmo_yam_lerobot_dataset import MolmoYamLeRobotDataset
from optimist_data.molmo_yam_lerobot_dataset import discover_molmo_yam_specs
from optimist_data.robocoin_lerobot_dataset import ALLOWED_ROBOT_TYPES
from optimist_data.robocoin_lerobot_dataset import RoboCOINLeRobotDataset
from optimist_data.robocoin_lerobot_dataset import discover_robocoin_specs
from optimist_data.robocoin_lerobot_dataset import robot_type_from_repo_id
from optimist_data.xarm_real_lerobot_dataset import XARM_REAL_CAMERA_KEYS
from optimist_data.xarm_real_lerobot_dataset import XarmRealLeRobotDataset
from optimist_data.xarm_real_lerobot_dataset import discover_xarm_real_specs

logger = logging.getLogger(__name__)

# `robocoin_b` is a second, independent RoboCOIN side (distinct ds_kind so the app's per-kind
# panels/caches don't collide) — used to compare two RoboCOIN repos directly. Same build as `robocoin`.
# `agibot_beta` is AgiBot World Beta (composite-only v3 LeRobot); it targets the same unified
# layout as AgiBot-2026 with Beta's own gripper ranges and splits tiled videos into cam_0/1/2.
# `abc` is ABC-130k: the same bimanual YAM embodiment as `yam` (identical loader / FK / composite),
# differing only in discovery — so it reuses YAM's build recipe and adds a discovery branch.
DatasetKind = Literal["agibot", "agibot_beta", "robocoin", "robocoin_b", "xarm", "yam", "abc", "worldengine"]

# The app reads state via the bulk path and never consumes the action chunk, so the
# exact chunk size is immaterial — kept small to minimize the per-frame delta read
# during camera decode.
_ACTION_CHUNK_SIZE = 16
_IMAGE_SIZE = 224
# The action view computes these offsets from entire trajectories, independently of camera decode.
ACTION_VIEW_HORIZON = 30

# Cap on episodes swept for the whole-dataset gripper stats (global [min, max] + histogram). Those
# feed only the gripper affine, whose range a few hundred episodes estimate well. An uncapped sweep
# reads and caches every episode's state parquet, which exhausts memory on a large single-repo dataset
# (ABC-130k is 130917 episodes in one repo); the sample is evenly strided so it spans the dataset.
_GRIPPER_STATS_MAX_EPISODES = 400

# The unified bimanual spaces every dataset is compared in: a 16D absolute state (per arm,
# position + xyzw quaternion + gripper) and a 20D action (per arm, position + 6D rotation +
# gripper). Exposed so the matcher, visualization, and time-series modules can slice dimensions
# by name. The two layouts share positions at 0:6 but diverge after: the state carries
# quaternions at 6:14 and grippers at 14:16, the action carries 6D rotations at 6:18 and grippers
# at 18:20 — so anything relating the two must pair dimensions by name, never by index.
UNIFIED_STATE_SPEC = _spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
UNIFIED_ACTION_SPEC = _spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC


@dataclasses.dataclass(frozen=True)
class _DatasetBuild:
    """Per-dataset construction recipe (the bits a TrainConfig sub-factory would set)."""

    dataset_cls: type
    state_mapping: _spaces.ActionSpaceMapping
    action_mapping: _spaces.ActionSpaceMapping
    extra_kwargs: dict


_BUILDS: dict[str, _DatasetBuild] = {
    "robocoin": _DatasetBuild(
        dataset_cls=RoboCOINLeRobotDataset,
        state_mapping=_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
        action_mapping=_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D,
        extra_kwargs={"use_eef": True, "filter_30fps_only": True},
    ),
    "agibot": _DatasetBuild(
        dataset_cls=AgiBotWorldLeRobotDataset,
        state_mapping=_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D,
        action_mapping=_spaces.AGIBOT_ACTION_TO_BIMANUAL_EEF_20D,
        extra_kwargs={"camera_keys": AGIBOT_CAMERA_KEYS},
    ),
    # Beta targets the same unified layout as AgiBot-2026 but has its own pose and gripper
    # corrections. Its tiled videos are split into the three positional camera views.
    "agibot_beta": _DatasetBuild(
        dataset_cls=AgiBotBetaLeRobotDataset,
        state_mapping=_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D,
        action_mapping=_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D,
        extra_kwargs={
            "camera_keys": AGIBOT_BETA_CAMERA_KEYS,
            "image_views": (
                _image_view_config.ImageViewConfig(
                    output_key="composite_image",
                    camera_layout=AGIBOT_BETA_CAMERA_KEYS,
                    composite_height=448,
                    composite_width=544,
                    offsets=(0.0,),
                    normalize_to="unit",
                ),
            ),
        },
    ),
    "xarm": _DatasetBuild(
        dataset_cls=XarmRealLeRobotDataset,
        state_mapping=_spaces.XARM_REAL_STATE_TO_BIMANUAL_EEF_16D,
        action_mapping=_spaces.XARM_REAL_ACTION_TO_BIMANUAL_EEF_20D,
        extra_kwargs={"camera_keys": XARM_REAL_CAMERA_KEYS},
    ),
    # YAM is joint-space: apply_forward_kinematics projects the 14D joints to EEF before the
    # mapping, which is the same function (`joints_to_bimanual_eef`) the robot runs when serving.
    "yam": _DatasetBuild(
        dataset_cls=MolmoYamLeRobotDataset,
        state_mapping=_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        action_mapping=_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
        # YAM ships no native per-camera videos — its three views are tiled in one composite mp4.
        # A single-offset composite image_view makes assemble_frame_at read the current composite
        # frame (top-full / bottom-left / bottom-right); `_composite_camera_frames` crops it into cam_0/1/2.
        extra_kwargs={
            "camera_keys": MOLMO_YAM_CAMERA_KEYS,
            "apply_forward_kinematics": True,
            "image_views": (
                _image_view_config.ImageViewConfig(
                    output_key="composite_image",
                    camera_layout=MOLMO_YAM_CAMERA_KEYS,
                    composite_height=448,
                    composite_width=544,
                    offsets=(0.0,),
                    normalize_to="unit",
                ),
            ),
        },
    ),
}
# Second RoboCOIN side: identical build, distinct key (see DatasetKind note).
_BUILDS["robocoin_b"] = _BUILDS["robocoin"]
# WorldEngine's arm bases sit further apart than the YAM bimanual model's 0.62 m: at that spacing its grippers cross
# in most two-handed frames. 0.93 m is an estimate: the largest, over episodes, of the smallest spacing at which the
# grippers stop crossing (about 0.90 m), plus clearance for the fingers; the rig's calibration is not published.
_WORLDENGINE_EEF_CALIBRATION = dataclasses.replace(
    _yam_kinematics.DEFAULT_EEF_CALIBRATION, right_base_position=np.array([0.0, -0.93, 0.0])
)


class _WorldEngineLeRobotDataset(MolmoYamLeRobotDataset):
    """MolmoYAM loader that projects WorldEngine's joints with its estimated arm-base spacing."""

    def _project_joints(
        self,
        joints: at.Float[np.ndarray, "*b 14"],
        calibration: _yam_kinematics.YamEefCalibration | None = None,
    ) -> at.Float[np.ndarray, "*b d"]:
        if calibration is None:
            calibration = _WORLDENGINE_EEF_CALIBRATION
        return super()._project_joints(joints, calibration)


# WorldEngine is the YAM embodiment again, converted to the MolmoYAM layout but with one mp4 per camera, so it
# takes the native-camera path. The converter drops each episode's reset tail, so the terminal offset is 0.
_BUILDS["worldengine"] = _DatasetBuild(
    dataset_cls=_WorldEngineLeRobotDataset,
    state_mapping=_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
    action_mapping=_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
    extra_kwargs={
        "camera_keys": MOLMO_YAM_CAMERA_KEYS,
        "apply_forward_kinematics": True,
        "terminal_offset_seconds": 0.0,
    },
)
# ABC-130k is the same YAM embodiment/loader/composite as molmo; only discovery differs
# (`_resolve_specs`). It uses the same FK, validated to reproduce ABC's
# ground-truth `ee_pose`.
_BUILDS["abc"] = _BUILDS["yam"]


def _chunk_wise_delta_at_horizon(action: np.ndarray, state: np.ndarray, horizon_offset: int) -> np.ndarray:
    """Chunk position `horizon_offset` of the chunk-wise delta, as a per-frame series.

    The chunk at frame `t` is `action[t : t+H]`; its delta is taken against the reference `state[t]`.
    This returns the `h = horizon_offset` slice over all valid `t` — so `h=0` is the (structurally
    tiny) immediate action and larger `h` shows the real future displacement the model is
    conditioned on.

    The delta itself is `transforms.chunk_wise_delta_actions`, the function training calls, rather
    than a local reimplementation: the action and state layouts differ (6D rotations at 6:18 and
    grippers at 18:20 against quaternions at 6:14 and grippers at 14:16), so the pairing has to go
    through the spec dimension names, and rotations compose as `R_action @ R_state^-1` rather than
    subtracting componentwise.
    """
    num_frames = action.shape[0]
    horizon_offset = max(0, min(horizon_offset, num_frames - 1))
    shifted_action = action[horizon_offset:]  # action[t+h], aligned so index 0 -> frame t=0
    reference_state = state[: num_frames - horizon_offset]  # state[t]
    # A horizon of one: the transform expects [..., horizon, action_dim] against [..., state_dim].
    delta = _transforms.chunk_wise_delta_actions(
        shifted_action[:, None, :].astype(np.float32),
        reference_state.astype(np.float32),
        UNIFIED_ACTION_SPEC,
        UNIFIED_STATE_SPEC,
    )
    return delta[:, 0, :]


def _absolute_action_to_state(action: np.ndarray) -> np.ndarray:
    """Convert canonical absolute 20D actions to the canonical 16D pose layout used by the renderer."""
    if action.shape[-1] != UNIFIED_ACTION_SPEC.total_dim:
        raise ValueError(f"Expected {UNIFIED_ACTION_SPEC.total_dim}D canonical actions, got shape {action.shape}.")
    state = np.empty((*action.shape[:-1], UNIFIED_STATE_SPEC.total_dim), dtype=action.dtype)
    state[..., 0:6] = action[..., 0:6]
    state[..., 6:10] = _spaces.rot6d_to_quat_xyzw_np(action[..., 6:12])
    state[..., 10:14] = _spaces.rot6d_to_quat_xyzw_np(action[..., 12:18])
    state[..., 14:16] = action[..., 18:20]
    return state


def _decode_chunk_delta_at_horizon(delta: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Decode one canonical chunk position back to absolute actions with the training inverse transform."""
    if delta.shape[0] != state.shape[0]:
        raise ValueError(f"Delta/state length mismatch: {delta.shape[0]} != {state.shape[0]}.")
    absolute = _transforms.inverse_chunk_wise_delta_actions(
        delta[:, None, :],
        state,
        UNIFIED_ACTION_SPEC,
        UNIFIED_STATE_SPEC,
    )
    return absolute[:, 0, :]


def _limit_episodes_per_spec(
    specs: Sequence[_lerobot_rl_dataset.LeRobotDatasetSpec], max_episodes: int
) -> tuple[_lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """Restrict each spec to its first `max_episodes` episodes by positional rank.

    Intended for a **partial local mirror**: the training datasets are large enough that only a
    prefix is worth copying off GCS, but their `meta/` still declares every episode, so the
    accessor would otherwise enumerate — and the isolation sweep would try to read — episodes whose
    parquet and video are not on disk. Narrowing `keep_episode_indices` is the honest way to say
    "these are the episodes I have": it is the same field the train/val carve-out uses, and the
    loader builds its episode boundaries from it.

    Composes with an existing restriction (a split carve-out) by intersecting rather than
    replacing, so `--split val --max-episodes N` stays the first N *val* episodes.
    """
    if max_episodes < 1:
        raise ValueError(f"max_episodes must be >= 1, got {max_episodes}.")
    limited = []
    for spec in specs:
        if spec.keep_episode_indices is None:
            keep = tuple(range(max_episodes))
        else:
            keep = tuple(sorted(spec.keep_episode_indices)[:max_episodes])
        limited.append(dataclasses.replace(spec, keep_episode_indices=keep))
    return tuple(limited)


def dim_ranges(spec: _spaces.StateActionSpaceSpec) -> dict[str, tuple[int, int]]:
    """Map each dimension's semantic name to its `(start, end)` slice in the vector."""
    return {d.name: (d.start_idx, d.end_idx) for d in spec.dimensions}


def _task_diverse_specs(
    specs: Sequence[_lerobot_rl_dataset.LeRobotDatasetSpec], max_specs: int
) -> list[_lerobot_rl_dataset.LeRobotDatasetSpec]:
    """Pick `max_specs` specs round-robined across tasks, so every task is represented.

    A spec's name is ``<dataset>/<paradigm>/<env>/<task>/<session>`` (AgiBot) or
    ``<dataset>/<repo>`` (RoboCOIN); the task key is the second-to-last path segment, so
    AgiBot groups by ``task_<id>`` and RoboCOIN collapses to one group (its specs are already
    distinct repos, so the result there is the original head order). Within a task, original
    discovery order is preserved; tasks are visited in first-appearance order.
    """
    by_task: dict[str, list[_lerobot_rl_dataset.LeRobotDatasetSpec]] = {}
    for spec in specs:
        # Task key is the second-to-last path segment for multi-segment names (AgiBot/RoboCOIN);
        # single-segment names (e.g. YAM's "molmo_yam") are their own group.
        task_key = spec.name.split("/")[-2] if "/" in spec.name else spec.name
        by_task.setdefault(task_key, []).append(spec)
    selected: list[_lerobot_rl_dataset.LeRobotDatasetSpec] = []
    for rank in range(max(len(task_specs) for task_specs in by_task.values())):
        if len(selected) >= max_specs:
            break
        for task_specs in by_task.values():
            if rank < len(task_specs) and len(selected) < max_specs:
                selected.append(task_specs[rank])
    return selected


def _robocoin_family_diverse_specs(
    specs: Sequence[_lerobot_rl_dataset.LeRobotDatasetSpec], max_specs: int
) -> list[_lerobot_rl_dataset.LeRobotDatasetSpec]:
    """Round-robin RoboCOIN repositories across robot families before applying the cap."""
    if max_specs <= 0:
        return []
    by_family: dict[str, list[_lerobot_rl_dataset.LeRobotDatasetSpec]] = {
        robot_type: [] for robot_type in ALLOWED_ROBOT_TYPES
    }
    for spec in specs:
        by_family[robot_type_from_repo_id(spec.repo_id)].append(spec)
    selected: list[_lerobot_rl_dataset.LeRobotDatasetSpec] = []
    for rank in range(max(len(family_specs) for family_specs in by_family.values())):
        for family_specs in by_family.values():
            if rank < len(family_specs):
                selected.append(family_specs[rank])
                if len(selected) == max_specs:
                    return selected
    return selected


@dataclasses.dataclass(frozen=True)
class EpisodeRef:
    """Locator for one episode within an accessor's bounded dataset.

    `[ep_start, ep_end)` is the episode's global frame range in dataset `ds_idx`;
    frame `j` of the episode is global index `ep_start + j`. All series for this
    episode are indexed by that same `j`, so state and camera frames stay aligned.
    """

    ds_idx: int
    episode_idx: int
    repo_name: str
    fps: float
    ep_start: int
    ep_end: int

    @property
    def num_frames(self) -> int:
        return self.ep_end - self.ep_start


@dataclasses.dataclass
class Trajectory:
    """Whole-episode (or snippet) series in the unified space."""

    ds_kind: DatasetKind
    repo_name: str
    episode_idx: int
    fps: float
    state: np.ndarray  # [T, 16] absolute unified arm state
    prompt: str
    cams: dict[str, np.ndarray] | None = None  # cam_0/1/2 -> [T, H, W, 3] uint8


class DatasetAccessor:
    def __init__(
        self,
        *,
        ds_kind: DatasetKind,
        dataset_root: str,
        split: Literal["train", "val", "all"] = "all",
        only_names: Sequence[str] | None = None,
        task_id_filter: Sequence[str] | None = None,
        paradigms: Sequence[str] | None = None,
        max_specs: int | None = None,
        max_episodes_per_spec: int | None = None,
        state_corrections: dict[str, _spaces.GroupCorrection] | None = None,
        action_corrections: dict[str, _spaces.GroupCorrection] | None = None,
        ee_pose_only: bool = False,
    ) -> None:
        if ds_kind not in _BUILDS:
            raise ValueError(f"ds_kind must be one of {tuple(_BUILDS)}; got {ds_kind!r}.")
        self.ds_kind: DatasetKind = ds_kind
        self._build = _BUILDS[ds_kind]
        self._ee_pose_only = ee_pose_only
        # Optional per-group corrections (from a generated mapping) bring this dataset's
        # unified vector into the canonical convention; None = the historical raw mapping.
        self.state_mapping = self._build.state_mapping
        self._action_mapping = self._build.action_mapping
        if state_corrections:
            self.state_mapping = dataclasses.replace(self.state_mapping, corrections=state_corrections)
        if action_corrections:
            self._action_mapping = dataclasses.replace(self._action_mapping, corrections=action_corrections)

        self._specs = self._resolve_specs(
            ds_kind,
            dataset_root=dataset_root,
            split=split,
            only_names=only_names,
            task_id_filter=task_id_filter,
            paradigms=paradigms,
            max_specs=max_specs,
            ee_pose_only=ee_pose_only,
        )
        if max_episodes_per_spec is not None:
            self._specs = _limit_episodes_per_spec(self._specs, max_episodes_per_spec)

        # Workhorse instance: metadata + bulk parquet reads, no image decode.
        self._ds = self._make_dataset(include_images=False)
        # Cache of native (pre-mapping) whole-episode (state, action), keyed by (ds_idx, episode_idx).
        self._native_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        # Image-decode instance lazily built on first camera request.
        self._ds_images: _lerobot_rl_dataset.BaseLeRobotRlDataset | None = None

        logger.info(
            "DatasetAccessor[%s]: %d specs, %d episodes (split=%s).",
            ds_kind,
            len(self._specs),
            sum(len(b) for b in self._ds.episode_boundaries),
            split,
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_specs(
        ds_kind: DatasetKind,
        *,
        dataset_root: str,
        split: Literal["train", "val", "all"],
        only_names: Sequence[str] | None,
        task_id_filter: Sequence[str] | None,
        paradigms: Sequence[str] | None,
        max_specs: int | None,
        ee_pose_only: bool = False,
    ) -> tuple[_lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
        if ds_kind in ("robocoin", "robocoin_b"):
            specs = discover_robocoin_specs(
                dataset_root,
                split=split,
                only_names=tuple(only_names) if only_names else None,
                composite_video_root=None,
            )
        elif ds_kind == "xarm":
            specs = discover_xarm_real_specs(
                dataset_root,
                split=split,
                only_names=tuple(only_names) if only_names else None,
            )
        elif ds_kind == "yam":
            # Single LeRobot repo; `only_names` and `task_id_filter` do not apply.
            specs = discover_molmo_yam_specs(dataset_root, split=split)
        elif ds_kind == "abc":
            # ABC-130k v2.1 per-episode tree; `composite_videos=True` reads the tiled composite mp4s
            # (ABC has no per-camera videos), which the YAM composite image_view then splits.
            specs = discover_abc_specs(dataset_root, split=split, composite_videos=True, ee_pose_only=ee_pose_only)
        elif ds_kind == "worldengine":
            # One merged repo with per-camera mp4s; `only_names` and `task_id_filter` do not apply.
            specs = discover_molmo_yam_specs(dataset_root, split=split, composite_videos=False, name="worldengine")
        elif ds_kind == "agibot_beta":
            # `composite_videos_subdir="videos"` makes each spec read the precomposed composite mp4s
            # (Beta has no per-camera videos); the composite image_view in `_BUILDS` then splits them.
            specs = discover_agibot_beta_specs(dataset_root, split=split, composite_videos_subdir="videos")
        else:
            specs = discover_agibot_specs(
                dataset_root,
                paradigms=tuple(paradigms) if paradigms else AGIBOT_PARADIGMS,
                split=split,
                task_id_filter=tuple(task_id_filter) if task_id_filter else None,
                composite_root=None,
            )
        # The accessor enables rl_mode only because some loaders expose state through that schema;
        # it never trains a value target. Match the five-dataset training config's truncation
        # contract so boundary transitions remain available for action-space inspection.
        specs = tuple(dataclasses.replace(spec, mask_value_loss_on_truncation=True) for spec in specs)
        if not specs:
            raise RuntimeError(
                f"No {ds_kind} specs discovered under {dataset_root} "
                f"(split={split}, only_names={only_names}, task_id_filter={task_id_filter})."
            )
        if max_specs is not None:
            # Round-robin across tasks rather than head-truncating: AgiBot discovery emits all
            # of one task's session shards before the next task's, so `specs[:max_specs]` would
            # keep only the first task(s) and silently drop the rest — defeating the form's
            # cross-task consistency check (and, when a task was explicitly requested, dropping
            # it without error). Truncating also drops the sum-to-1 weight normalization
            # `discover_*` applied, and the loader asserts weights sum to 1.0 — so re-normalize.
            selected_specs = (
                _robocoin_family_diverse_specs(specs, max_specs)
                if ds_kind in ("robocoin", "robocoin_b")
                else _task_diverse_specs(specs, max_specs)
            )
            specs = _lerobot_rl_dataset.normalize_spec_weights(selected_specs)
        return specs

    def _make_dataset(self, *, include_images: bool) -> _lerobot_rl_dataset.BaseLeRobotRlDataset:
        # rl_mode=True so the per-frame parquet read includes `observation.state`
        # (RoboCOIN only adds it in rl_mode); the app ignores the reward/MC fields.
        extra_kwargs = dict(self._build.extra_kwargs)
        if self.ds_kind == "abc":
            extra_kwargs["calibrate_mount_from_ee_pose"] = self._ee_pose_only
        return self._build.dataset_cls(
            datasets=self._specs,
            action_chunk_size=_ACTION_CHUNK_SIZE,
            rl_mode=True,
            include_images=include_images,
            target_image_size=(_IMAGE_SIZE, _IMAGE_SIZE),
            unified_action_space_mapping=self._action_mapping,
            unified_state_mapping=self.state_mapping,
            **extra_kwargs,
        )

    @property
    def _images_dataset(self) -> _lerobot_rl_dataset.BaseLeRobotRlDataset:
        if self._ds_images is None:
            logger.info("DatasetAccessor[%s]: building image-decode instance ...", self.ds_kind)
            self._ds_images = self._make_dataset(include_images=True)
        return self._ds_images

    # ------------------------------------------------------------------
    # Episode enumeration + series access
    # ------------------------------------------------------------------
    def episodes(self) -> list[EpisodeRef]:
        """Every in-scope episode across the bounded spec list.

        Respects each spec's ``keep_episode_indices`` (the split carve-out or the ee_pose-only subset) so
        the browsable episode list matches what the dataset samples — those indices are positional, i.e.
        the same ``enumerate(boundaries)`` rank used here.
        """
        out: list[EpisodeRef] = []
        for ds_idx, boundaries in enumerate(self._ds.episode_boundaries):
            fps = float(self._ds.dataset_fps[ds_idx])
            spec = self._ds.dataset_specs[ds_idx]
            keep = set(spec.keep_episode_indices) if spec.keep_episode_indices is not None else None
            repo_name = spec.name
            for episode_idx, (ep_start, ep_end) in enumerate(boundaries):
                if keep is not None and episode_idx not in keep:
                    continue
                if int(ep_end) <= int(ep_start):
                    continue
                out.append(
                    EpisodeRef(
                        ds_idx=ds_idx,
                        episode_idx=episode_idx,
                        repo_name=repo_name,
                        fps=fps,
                        ep_start=int(ep_start),
                        ep_end=int(ep_end),
                    )
                )
        return out

    def _native(self, ep: EpisodeRef) -> tuple[np.ndarray, np.ndarray]:
        """Cached whole-episode native (pre-mapping) `(state, action)` via one bulk read."""
        key = (ep.ds_idx, ep.episode_idx)
        if key not in self._native_cache:
            state_native, action_native = self._ds.read_episode_native(ep.ds_idx, ep.episode_idx)
            self._native_cache[key] = (
                np.asarray(state_native, dtype=np.float32),
                np.asarray(action_native, dtype=np.float32),
            )
        return self._native_cache[key]

    def native_state(self, ep: EpisodeRef) -> np.ndarray:
        """Whole-episode native (pre-unified-mapping) state `[T, native_dim]`."""
        return self._native(ep)[0]

    def unified_state(self, ep: EpisodeRef) -> np.ndarray:
        """Whole-episode unified state `[T, 16]` (native bulk read + the training mapping)."""
        return self.state_mapping.apply_mapping_np(self.native_state(ep))

    def unified_action(self, ep: EpisodeRef) -> np.ndarray:
        """Whole-episode absolute unified action `[T, 20]` (native bulk read + the action mapping).

        Per arm: position (3), 6D rotation (6), gripper (1) — the space the served models predict in.
        """
        return self._action_mapping.apply_mapping_np(self._native(ep)[1])

    # ------------------------------------------------------------------
    # Action view: base-frame chunk deltas and absolute targets
    # ------------------------------------------------------------------
    def chunk_delta_action(
        self, ep: EpisodeRef, *, frame_slice: slice | None = None, horizon_offset: int = 0
    ) -> np.ndarray:
        """Chunk-wise-delta action `[T-h, 20]` at chunk position `horizon_offset` (`h`).

        Positions are offsets from `state[t]` and rotations are `R_action @ R_state^-1` in
        the base frame. Grippers retain their absolute commanded openings.
        """
        delta = _chunk_wise_delta_at_horizon(self.unified_action(ep), self.unified_state(ep), horizon_offset)
        return delta[frame_slice or slice(None)]

    def decoded_action_target(
        self, ep: EpisodeRef, *, frame_slice: slice | None = None, horizon_offset: int = 0
    ) -> np.ndarray:
        """Decode absolute 16D EEF targets after a round trip through the action view's transforms."""
        state = self.unified_state(ep)
        delta = _chunk_wise_delta_at_horizon(self.unified_action(ep), state, horizon_offset)
        absolute = _decode_chunk_delta_at_horizon(delta, state[: delta.shape[0]])
        target = _absolute_action_to_state(absolute)
        return target[frame_slice or slice(None)]

    def load_trajectory(self, ep: EpisodeRef, *, frame_slice: slice | None = None, with_images: bool) -> Trajectory:
        """Materialize a `Trajectory` for one episode (or a snippet via `frame_slice`).

        State comes from the bulk read; camera frames (only when `with_images`) are
        decoded per-frame for just the requested slice — the one place per-frame
        decode is unavoidable, kept small by only ever loading a snippet.
        """
        frame_slice = frame_slice or slice(None)
        state = self.unified_state(ep)[frame_slice]
        global_idxs = list(range(ep.ep_start, ep.ep_end))[frame_slice]
        prompt = self._frame_prompt(ep, global_idxs[len(global_idxs) // 2]) if global_idxs else ""
        cams = self._camera_frames(ep.ds_idx, global_idxs) if with_images else None
        return Trajectory(
            ds_kind=self.ds_kind,
            repo_name=ep.repo_name,
            episode_idx=ep.episode_idx,
            fps=ep.fps,
            state=state,
            prompt=prompt,
            cams=cams,
        )

    def raw_state(self, ep: EpisodeRef, *, frame_slice: slice | None = None) -> np.ndarray:
        """Native 16D arm state in this loader's projected layout before the unified mapping."""
        return self.native_state(ep)[frame_slice or slice(None)]

    def _frame_prompt(self, ep: EpisodeRef, global_idx: int) -> str:
        """Per-frame prompt via one `assemble_frame_at` (cheap: a single frame)."""
        frame = self._ds.assemble_frame_at(ep.ds_idx, global_idx, trajectory_mode=True)
        return str(frame.get("prompt", ""))

    def _camera_frames(self, ds_idx: int, global_idxs: Sequence[int]) -> dict[str, np.ndarray]:
        """Per-camera uint8 `[T, H, W, 3]` stacks for the given frames.

        Datasets with native per-camera videos expose `cam_0/1/2` directly. Composite-only
        datasets (YAM: three views tiled in one mp4) instead emit the composite image_view, which
        is split here into the same `cam_0/1/2` slots (top-full / bottom-left / bottom-right).
        """
        ds = self._images_dataset
        per_frame = [ds.assemble_frame_at(ds_idx, gi, trajectory_mode=True) for gi in global_idxs]
        observation = per_frame[0]["observation"]
        cam_keys = [cam_key for cam_key in ("cam_0", "cam_1", "cam_2") if cam_key in observation]
        if cam_keys:
            return {
                cam_key: np.stack([np.asarray(frame["observation"][cam_key]) for frame in per_frame])
                for cam_key in cam_keys
            }
        return self._composite_camera_frames(per_frame)

    def _composite_camera_frames(self, per_frame: Sequence[dict]) -> dict[str, np.ndarray]:
        """Split each frame's tiled composite image into cam_0 (top-full) / cam_1 (bottom-left) /
        cam_2 (bottom-right) uint8 `[T, H, W, 3]` stacks. The composite layout is the FastWAM tiling
        the image_view emits: top half full width, bottom half split into two equal tiles."""
        image_views = self._build.extra_kwargs.get("image_views", ())
        if not image_views:
            raise RuntimeError(f"{self.ds_kind}: no native cameras and no composite image_view to split.")
        output_key = image_views[0].output_key
        slots: dict[str, list[np.ndarray]] = {"cam_0": [], "cam_1": [], "cam_2": []}
        for frame in per_frame:
            # image_view output is [3, T, H, W] float in [0, 1] (normalize_to="unit"); take t=0 -> [H, W, 3].
            composite = np.transpose(np.asarray(frame[output_key])[:, 0], (1, 2, 0))
            height, width = composite.shape[:2]
            half_h, half_w = height // 2, width // 2
            tiles = (composite[:half_h, :], composite[half_h:, :half_w], composite[half_h:, half_w:])
            for slot_key, tile in zip(("cam_0", "cam_1", "cam_2"), tiles, strict=True):
                slots[slot_key].append(np.clip(tile * 255.0, 0, 255).astype(np.uint8))
        return {slot_key: np.stack(frames) for slot_key, frames in slots.items()}

    def _episodes_for_gripper_stats(self) -> list[EpisodeRef]:
        """Episode sample for the whole-dataset gripper stats, capped and evenly strided.

        Bounds the sweep to `_GRIPPER_STATS_MAX_EPISODES` so a large single-repo dataset does not
        read + cache every episode; the stride spans the dataset. Logs when it subsamples so the
        cap is visible, not silent.
        """
        episodes = self.episodes()
        if len(episodes) <= _GRIPPER_STATS_MAX_EPISODES:
            return episodes
        stride = len(episodes) / _GRIPPER_STATS_MAX_EPISODES
        sampled = [episodes[int(rank * stride)] for rank in range(_GRIPPER_STATS_MAX_EPISODES)]
        logger.info(
            "DatasetAccessor[%s]: gripper stats over %d of %d episodes (evenly strided).",
            self.ds_kind,
            len(sampled),
            len(episodes),
        )
        return sampled

    def gripper_global_range(self, unified_gripper_index: int) -> tuple[float, float]:
        """Min/max of one gripper dimension over the gripper-stats episode sample (the affine range).

        The gather is value-preserving, so the unified gripper value equals the raw source
        gripper value; scanning the unified series therefore gives the `[min, max]` the
        correction needs to remap to the canonical `[0, 1]`. Cheap: native state is cached.
        """
        low = float("inf")
        high = float("-inf")
        for ep in self._episodes_for_gripper_stats():
            values = self.unified_state(ep)[:, unified_gripper_index]
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
        if not np.isfinite(low) or not np.isfinite(high):
            raise RuntimeError(f"No gripper values found for unified index {unified_gripper_index}.")
        return low, high

    def gripper_value_distribution(
        self, unified_gripper_index: int, *, num_bins: int = 60, high_percentile: float = 99.0
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """`(counts, bin_edges, robust_max)` for one gripper dimension over the gripper-stats sample.

        The histogram surfaces the value distribution behind the global [min, max] the affine uses
        (a sparse glitch shows up as a lone outlier bin); `robust_max` is the `high_percentile`-th
        percentile, an outlier-resistant replacement for the raw global max. Cheap: native is cached.
        """
        values = np.concatenate(
            [self.unified_state(ep)[:, unified_gripper_index] for ep in self._episodes_for_gripper_stats()]
        )
        counts, bin_edges = np.histogram(values, bins=num_bins)
        return counts, bin_edges, float(np.percentile(values, high_percentile))
