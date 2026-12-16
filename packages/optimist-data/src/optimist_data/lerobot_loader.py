"""LeRobot datasets as model inputs: building the datasets a data config names, their transforms, the validation
datasets, the multi-worker torch loader and the per-host dataset cache.

Everything here takes data-side settings (a `DataConfig`, its factory, the model's `ModelDataSpec`); the trainer's
entry points, which read those settings off a `TrainConfig`, live in `training.data_loader`.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
import concurrent.futures
import dataclasses
import enum
import hashlib
import io
import logging
from multiprocessing import context as _multiprocessing_context
from multiprocessing import reduction as _multiprocessing_reduction
from multiprocessing import resource_tracker as _multiprocessing_resource_tracker
import os
import pathlib
import pickle
import shutil
import sys
from typing import TYPE_CHECKING, Any, NoReturn, Protocol, SupportsIndex, TypeVar
import uuid

from etils import epath
import filelock
import jax
import ml_dtypes
import numpy as np
import torch

import optimist_core.array_typing as at
import optimist_core.normalize as _normalize
import optimist_core.transforms as _transforms
from optimist_data import argus_step_tables
from optimist_data import data_config as _config_core
from optimist_data import dataset_shard_plan
from optimist_data import lerobot_dataset_gcs_utils
from optimist_data import shard_eligibility as _shard_eligibility
from optimist_data.data_config import field_omitted_at_default
from optimist_data.data_configs import worldengine as _worldengine
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset
from optimist_data.rolling_fragments import loader as rolling_fragment_loader

if TYPE_CHECKING:
    from optimist_data.joint_lerobot_dataset import JointLeRobotDataset

T_co = TypeVar("T_co", covariant=True)

type TrainingBatch = dict[str, Any]

# Bump when reader changes can alter serialized state or sample semantics without changing the factory or plan.
# Version 5 rebuilds persistent readers with the release timing and padding rules.
_LEROBOT_DATASET_CACHE_VERSION = 5
_LEROBOT_DATASET_CACHE_DESCRIPTOR_NAME = "dataset.pickle"
_LEROBOT_DATASET_CACHE_COPY_CHUNK_BYTES = 64 * 1024 * 1024


def _dataset_cache_key_includes_field(instance: object, field: dataclasses.Field) -> bool:
    marker = field.metadata.get("dataset_cache_key", True)
    if marker is False:
        return False
    if marker is True or marker == "omit_if_default":
        return not field_omitted_at_default(instance, field, "dataset_cache_key")
    raise ValueError(
        f"Unsupported dataset_cache_key marker {marker!r} on {type(instance).__qualname__}.{field.name}; "
        'expected True, False or "omit_if_default".'
    )


def _applied_arm_geometry_of_data_factory(factory: _config_core.DataConfigFactory) -> dict[str, list[float]]:
    """The arm geometry the loader of a LeRobot data factory applies from code constants that none of its fields names,
    for each constant that differs from its legacy value (`shard_eligibility.applied_arm_geometry`). A factory that is
    not a LeRobot source has none.

    MolmoYAM's default rig applies to the plain `molmo_yam` factory that projects its joints; the ABC and WorldEngine
    factories that load through the same class name their own rig. WorldEngine's audited placement uses
    its own audited spacing. The eligibility signature already follows both by value, so they enter the cache key only.
    """
    dataset_kind = getattr(factory, "dataset_kind", None)
    arm_placement = getattr(factory, "arm_placement", "estimated")
    return _shard_eligibility.applied_arm_geometry(
        dataset_kind,
        fineart_arm_placement=arm_placement,
        robomind2_setups=getattr(factory, "setups", ()),
        molmo_yam_projects_joints=getattr(factory, "apply_forward_kinematics", False),
        worldengine_audited_spacing_m=(
            float(_worldengine.AUDITED_RIGHT_BASE_SPACING_M)
            if dataset_kind == "worldengine" and arm_placement == "audited"
            else None
        ),
    )


def _canonical_dataset_cache_key_value(value: object) -> object:
    """Convert supported config state to deterministic, type-tagged values for hashing.

    A dataclass field's `metadata={"dataset_cache_key": ...}` marker selects how it enters the key:
    `True` (the default) includes it; `False` omits it, for fields that only shape transforms applied after
    the dataset is built; `"omit_if_default"` omits it while it equals its plain default, so a field added
    later keeps every existing cache entry valid for configs that leave it unset. That marker requires a plain
    `default` (a `default_factory` has no value to compare against).

    A LeRobot data factory whose loader places its arms from code constants adds them as a trailing entry (see
    `_applied_arm_geometry_of_data_factory`), so a cache built under other constants is not reused.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        canonical_dataclass = (
            "dataclass",
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                (field.name, _canonical_dataset_cache_key_value(getattr(value, field.name)))
                for field in dataclasses.fields(value)
                if _dataset_cache_key_includes_field(value, field)
            ),
        )
        applied_arm_geometry = (
            _applied_arm_geometry_of_data_factory(value) if isinstance(value, _config_core.DataConfigFactory) else {}
        )
        if not applied_arm_geometry:
            return canonical_dataclass
        geometry_entries = tuple(sorted((name, tuple(numbers)) for name, numbers in applied_arm_geometry.items()))
        return (*canonical_dataclass, ("applied_arm_geometry", geometry_entries))
    if isinstance(value, enum.Enum):
        return ("enum", type(value).__module__, type(value).__qualname__, value.name)
    if isinstance(value, Mapping):
        entries = [
            (_canonical_dataset_cache_key_value(key), _canonical_dataset_cache_key_value(item))
            for key, item in value.items()
        ]
        return ("mapping", tuple(sorted(entries, key=lambda entry: repr(entry[0]))))
    if isinstance(value, (tuple, list)):
        return ("sequence", tuple(_canonical_dataset_cache_key_value(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return (
            type(value).__name__,
            tuple(sorted((_canonical_dataset_cache_key_value(item) for item in value), key=repr)),
        )
    if isinstance(value, os.PathLike):
        return ("path", os.fspath(value))
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return (
            "ndarray",
            array.dtype.str,
            tuple(array.shape),
            hashlib.sha256(array.view(np.uint8)).hexdigest(),
        )
    if isinstance(value, np.generic):
        return ("numpy-scalar", value.dtype.str, value.item())
    if callable(value):
        # A name alone cannot identify a partial's arguments, a closure's captures or a method's receiver.
        module_name = getattr(value, "__module__", None)
        name = getattr(value, "__qualname__", None)
        if module_name and module_name != "__main__" and name and "<" not in name:
            resolved = sys.modules.get(module_name)
            for part in name.split("."):
                resolved = getattr(resolved, part, None)
            if resolved is value:
                return ("type" if isinstance(value, type) else "callable", module_name, name)
        raise TypeError(
            f"Ambiguous callable in LeRobot dataset cache key ({type(value).__qualname__}): "
            "use a module-qualified function or class, or a dataclass with explicit state."
        )
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return value
    if hasattr(value, "__dict__"):
        return (
            "object",
            type(value).__module__,
            type(value).__qualname__,
            tuple(sorted((name, _canonical_dataset_cache_key_value(item)) for name, item in vars(value).items())),
        )
    raise TypeError(f"Unsupported LeRobot dataset cache-key value {type(value).__module__}.{type(value).__qualname__}")


def build_lerobot_dataset_cache_key(
    config_name: str,
    data_factory: _config_core.DataConfigFactory,
    state_history_contract: dict[str, object] | None,
    *,
    catalog_id: str,
    plan_id: str,
    process_index: int,
    action_horizon: int,
) -> str:
    """Return the SHA-256 cache key for one host's rolling-plan dataset of the run `config_name`.

    `state_history_contract` is the model's (`expert_state_history_contract`): the history layout is model state the
    data config only mirrors (the lags), so it binds the cache separately, since a dataset built under another
    contract holds differently shaped samples.
    """
    payload = (
        _LEROBOT_DATASET_CACHE_VERSION,
        config_name,
        catalog_id,
        plan_id,
        process_index,
        action_horizon,
        _canonical_dataset_cache_key_value(data_factory),
    )
    if state_history_contract is not None:
        payload = (*payload, ("state_history_contract", _canonical_dataset_cache_key_value(state_history_contract)))
    return hashlib.sha256(repr(payload).encode()).hexdigest()


def _is_numeric_array(v: object) -> bool:
    """Reject NumPy string and bytes arrays from batches passed to JAX sharding."""
    if not isinstance(v, np.ndarray):
        return True
    return not np.issubdtype(v.dtype, np.str_) and not np.issubdtype(v.dtype, np.bytes_)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    @property
    def dataset_size(self) -> int | None:
        """Return the number of examples in this host's dataset when known."""
        raise NotImplementedError("Subclasses of DataLoader should implement dataset_size.")

    def data_config(self) -> _config_core.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")

    def acknowledge_consumed_batch(self) -> None:
        """Mark the most recently yielded batch as consumed so its resources can be released."""
        raise NotImplementedError("Subclasses of DataLoader should implement acknowledge_consumed_batch.")

    def close(self) -> None:
        """Release worker processes and other loader-owned resources."""
        raise NotImplementedError("Subclasses of DataLoader should implement close.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


# Loader-control metadata preserved through the transform pipeline without normalization.
# Fragment keys carry lease and weighting state; validation keys group consecutive samples
# into one trajectory video.
_ALWAYS_PASSTHROUGH_KEYS: tuple[str, ...] = (
    "repo_id",
    "is_val_only",
    "sub_dataset_name",
    "_fragment_id",
    "_fragment_lease_id",
    "_validation_traj_idx",
    "_validation_is_last_sample",
    "_validation_episode_idx",
    "_validation_sample_idx",
    "_validation_start_frame",
)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            passthrough = {k: sample[k] for k in _ALWAYS_PASSTHROUGH_KEYS if k in sample}
            sample_for_transform = {k: v for k, v in sample.items() if k not in passthrough} if passthrough else sample

            if self._is_batched:
                # Top-level values may themselves be dicts (e.g. `observation`), not arrays,
                # so walk leaves to find the first array and read the batch axis off it.
                batch_size = next(
                    leaf.shape[0]
                    for leaf in jax.tree_util.tree_leaves(sample_for_transform)
                    if hasattr(leaf, "shape") and leaf.shape
                )

                individual_samples = [
                    jax.tree.map(lambda x, i=i: x[i], sample_for_transform) for i in range(batch_size)
                ]
                transformed = [self._transform(s) for s in individual_samples]
                result = jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                result = self._transform(sample_for_transform)

            for k, v in passthrough.items():
                result[k] = v
            yield result

    def __len__(self) -> int:
        return len(self._dataset)

    def close(self) -> None:
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()


def create_lerobot_rl_dataset(
    data_config: _config_core.DataConfig,
    action_horizon: int,
    *,
    include_images: bool = True,
    compute_mc_returns: bool = True,
    verify_composite_paths: bool = True,
    build_missing_robocoin_precompute_cache: bool = False,
    preselected_start_frames_by_source: Mapping[dataset_shard_plan.DatasetSourceId, tuple[int, ...]] | None = None,
    shared_array_directory: str | None = None,
    shared_array_minimum_free_bytes: int = 0,
    _source_path: dataset_shard_plan.DatasetSourceId = (),
) -> "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset":
    """Dispatch for LeRobot-format RL dataset classes.

    Returns a `torch.utils.data.Dataset` (random-access). Shuffling, sharding,
    batching, and worker fan-out are handled by the surrounding DataLoader.

    `compute_mc_returns=False` skips Monte Carlo return precomputation for offline
    tools that only inspect the retained sample index.
    `verify_composite_paths=False` is reserved for rolling fragments, whose catalog
    pins and verifies every composite payload before a sample becomes ready.
    `build_missing_robocoin_precompute_cache=True` is reserved for the dedicated
    RoboCOIN cache builder; training must fail rather than perform this precompute.
    `preselected_start_frames_by_source` restricts each recursively addressed source to the
    catalog's global start-frame set before the transition index is built.
    """
    if data_config.lerobot_dataset_class == "joint":
        from optimist_data.joint_lerobot_dataset import JointLeRobotDataset

        if data_config.lerobot_sub_data_configs is None or data_config.lerobot_sub_weights is None:
            raise ValueError(
                "lerobot_dataset_class='joint' requires lerobot_sub_data_configs and "
                "lerobot_sub_weights to be set on DataConfig."
            )

        def create_sub_dataset(
            indexed_sub_data_config: tuple[int, _config_core.DataConfig],
        ) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
            sub_index, sub_data_config = indexed_sub_data_config
            sub_dataset = create_lerobot_rl_dataset(
                sub_data_config,
                action_horizon=action_horizon,
                include_images=include_images,
                compute_mc_returns=compute_mc_returns,
                verify_composite_paths=verify_composite_paths,
                build_missing_robocoin_precompute_cache=build_missing_robocoin_precompute_cache,
                preselected_start_frames_by_source=preselected_start_frames_by_source,
                shared_array_directory=shared_array_directory,
                shared_array_minimum_free_bytes=shared_array_minimum_free_bytes,
                _source_path=(*_source_path, sub_index),
            )
            _configure_joint_sub_dataset(sub_dataset, sub_data_config)
            return sub_dataset

        # Each sub-dataset performs independent metadata reads and precomputation.
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(data_config.lerobot_sub_data_configs)) as executor:
            sub_datasets = list(executor.map(create_sub_dataset, enumerate(data_config.lerobot_sub_data_configs)))
        return JointLeRobotDataset(
            sub_datasets=sub_datasets,
            sub_weights=data_config.lerobot_sub_weights,
            max_episodes_per_sub=data_config.lerobot_sub_max_episodes_for_norm_stats,
            sub_dataset_names=[sub_dc.repo_id for sub_dc in data_config.lerobot_sub_data_configs],
        )

    if data_config.lerobot_datasets is None:
        raise ValueError("lerobot_datasets must be set on DataConfig when using a LeRobot RL dataset class")
    preselected_start_frames_by_dataset = None
    if preselected_start_frames_by_source is not None:
        preselected_start_frames_by_dataset = {}
        for dataset_index in range(len(data_config.lerobot_datasets)):
            source_id = (*_source_path, dataset_index)
            if source_id not in preselected_start_frames_by_source:
                raise KeyError(f"Rolling fragment catalog is missing source {source_id}.")
            preselected_start_frames_by_dataset[dataset_index] = preselected_start_frames_by_source[source_id]

    dataset_kwargs: dict[str, Any] = {
        "datasets": data_config.lerobot_datasets,
        "action_chunk_size": action_horizon,
        "video_conditioning_action_horizon": data_config.video_conditioning_action_horizon,
        "rl_mode": data_config.rl_mode,
        "discount": data_config.discount,
        "reward_scale": data_config.reward_scale,
        "reward_bias": data_config.reward_bias,
        "include_images": include_images,
        "target_image_size": data_config.target_image_size,
        "max_num_demos": data_config.max_num_demos,
        "image_views": data_config.image_views,
        "camera_crop": data_config.camera_crop,
        "unified_action_space_mapping": data_config.unified_action_space_mapping,
        "unified_state_mapping": data_config.unified_state_mapping,
        "start_stride": data_config.start_stride,
        "max_episode_length_seconds": data_config.max_episode_length_seconds,
        "static_clip_filter": data_config.static_clip_filter,
        "achieved_actions": data_config.achieved_actions,
        "commanded_action_groups": data_config.commanded_action_groups,
        "action_fps": data_config.action_fps,
        "compute_mc_returns": compute_mc_returns,
        "verify_composite_paths": verify_composite_paths,
        "preselected_start_frames_by_dataset": preselected_start_frames_by_dataset,
        "shared_array_directory": shared_array_directory,
        "shared_array_minimum_free_bytes": shared_array_minimum_free_bytes,
        "latent_prompt_frame_offsets": data_config.latent_prompt_frame_offsets,
        "state_history_lag_seconds": data_config.state_history_lag_seconds,
        "state_history_lag_rounding": data_config.state_history_lag_rounding,
    }
    # Only the loaders that implement it accept the argument, so another loader fails loudly.
    if data_config.action_history_steps:
        dataset_kwargs["action_history_steps"] = data_config.action_history_steps
    if data_config.unscored_action_groups:
        dataset_kwargs["unscored_action_groups"] = data_config.unscored_action_groups
    if data_config.state_history_row_order != "most_recent_first":
        dataset_kwargs["state_history_row_order"] = data_config.state_history_row_order

    return _create_leaf_dataset(
        data_config, dataset_kwargs, build_missing_robocoin_precompute_cache=build_missing_robocoin_precompute_cache
    )


def _configure_joint_sub_dataset(
    dataset: "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset", config: _config_core.DataConfig
) -> None:
    """Attach per-source prompt tables before enabling their dependent prompts, returns and transitions."""
    if config.argus_step_table_path is not None:
        assert isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset)
        table = argus_step_tables.StepTable.load(config.argus_step_table_path)
        if config.argus_step_arm_prefixes:
            table = table.with_arm_prefixes()
        dataset.attach_argus_step_table(table, caption_sample_prompts=config.argus_step_caption_prompts)
    if config.flora_step_table_path is not None:
        assert isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset)
        dataset.attach_flora_step_table(
            argus_step_tables.StepTable.load(config.flora_step_table_path),
            flora_step_probability=config.flora_step_probability,
            step_goals=(
                None
                if config.flora_step_goals_path is None
                else argus_step_tables.StepGoals.load(config.flora_step_goals_path)
            ),
        )
    if config.now_next_prompts:
        assert isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset)
        dataset.use_now_next_prompts(config.now_next_step_rule, without_next=config.now_prompts_without_next)
    if config.flora_step_returns:
        assert isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset)
        dataset.use_flora_step_returns()
    if config.flora_step_goals_path is not None:
        assert isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset)
        dataset.use_flora_goal_transitions()
    if config.absent_arms or config.emits_arm_present:
        assert isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset)
        dataset.configure_arm_presence(config.absent_arms, emits_arm_present=config.emits_arm_present)


def _create_leaf_dataset(
    data_config: _config_core.DataConfig,
    dataset_kwargs: dict[str, Any],
    *,
    build_missing_robocoin_precompute_cache: bool,
) -> lerobot_rl_dataset.BaseLeRobotRlDataset:
    """Import only the requested loader and supply its dataset-specific options."""
    if data_config.lerobot_dataset_class == "xarm":
        from optimist_data.xarm_real_lerobot_dataset import XARM_REAL_CAMERA_KEYS as _XARM_REAL_CAMERA_KEYS
        from optimist_data.xarm_real_lerobot_dataset import XarmRealLeRobotDataset

        return XarmRealLeRobotDataset(
            camera_keys=_XARM_REAL_CAMERA_KEYS,
            **dataset_kwargs,
        )

    # Only the remaining loaders receive the config's subtask filters.
    dataset_kwargs["skip_subtask_instructions"] = data_config.skip_subtask_instructions
    dataset_kwargs["keep_subtask_instructions"] = data_config.keep_subtask_instructions

    if data_config.lerobot_dataset_class == "robocoin":
        from optimist_data.robocoin_lerobot_dataset import RoboCOINLeRobotDataset

        return RoboCOINLeRobotDataset(
            use_eef=data_config.robocoin_use_eef,
            filter_30fps_only=data_config.robocoin_filter_30fps_only,
            val_only_repos=data_config.robocoin_val_only_repos,
            right_base_placement=data_config.robocoin_right_base_placement,
            build_missing_precompute_cache=build_missing_robocoin_precompute_cache,
            **dataset_kwargs,
        )

    if data_config.lerobot_dataset_class == "agibot_world":
        from optimist_data.agibot_world_lerobot_dataset import AGIBOT_CAMERA_KEYS as _AGIBOT_CAMERA_KEYS
        from optimist_data.agibot_world_lerobot_dataset import AgiBotWorldLeRobotDataset

        return AgiBotWorldLeRobotDataset(
            camera_keys=_AGIBOT_CAMERA_KEYS,
            val_only_task_ids=data_config.agibot_val_only_task_ids,
            include_waist=data_config.agibot_include_waist,
            camera_motion_filter=data_config.agibot_camera_motion_filter,
            drop_frames_without_future_terminal_label=data_config.agibot_drop_frames_without_future_terminal_label,
            **dataset_kwargs,
        )

    if data_config.lerobot_dataset_class == "agibot_beta":
        from optimist_data.agibot_beta_lerobot_dataset import AGIBOT_BETA_CAMERA_KEYS as _AGIBOT_BETA_CAMERA_KEYS
        from optimist_data.agibot_beta_lerobot_dataset import AgiBotBetaLeRobotDataset

        return AgiBotBetaLeRobotDataset(
            camera_keys=_AGIBOT_BETA_CAMERA_KEYS,
            camera_motion_filter=data_config.agibot_beta_camera_motion_filter,
            drop_frames_without_future_terminal_label=data_config.agibot_beta_drop_frames_without_future_terminal_label,
            **dataset_kwargs,
        )

    if data_config.lerobot_dataset_class == "molmo_yam":
        from optimist_data.molmo_yam_lerobot_dataset import MOLMO_YAM_CAMERA_KEYS as _MOLMO_YAM_CAMERA_KEYS
        from optimist_data.molmo_yam_lerobot_dataset import MolmoYamLeRobotDataset

        if data_config.abc_subtask_prompts:
            from optimist_data.abc_lerobot_dataset import AbcLeRobotDataset

            dataset_class = AbcLeRobotDataset
        else:
            dataset_class = MolmoYamLeRobotDataset
        return dataset_class(
            apply_forward_kinematics=data_config.molmo_yam_apply_forward_kinematics,
            calibrate_mount_from_ee_pose=data_config.molmo_yam_calibrate_mount_from_ee_pose,
            gripper_types_path=data_config.molmo_yam_gripper_types_path,
            episode_calibration_table_path=data_config.molmo_yam_episode_calibration_table_path,
            episode_calibration_table_statuses=data_config.molmo_yam_episode_calibration_table_statuses,
            right_base_spacing_m=data_config.molmo_yam_right_base_spacing_m,
            joint_space_actions=data_config.molmo_yam_joint_space_actions,
            use_annotated_prompts=data_config.molmo_yam_use_annotated_prompts,
            prompt_overrides=data_config.molmo_yam_prompt_overrides,
            terminal_offset_seconds=data_config.molmo_yam_terminal_offset_seconds,
            use_episode_terminal_frames=data_config.molmo_yam_use_episode_terminal_frames,
            camera_keys=_MOLMO_YAM_CAMERA_KEYS,
            **dataset_kwargs,
        )

    if data_config.lerobot_dataset_class == "robomind2":
        from optimist_data.robomind2_lerobot_dataset import RoboMind2LeRobotDataset

        return RoboMind2LeRobotDataset(**dataset_kwargs)

    if data_config.lerobot_dataset_class == "realsource":
        from optimist_data.realsource_lerobot_dataset import RealSourceLeRobotDataset

        return RealSourceLeRobotDataset(**dataset_kwargs)

    if data_config.lerobot_dataset_class == "fineart":
        from optimist_data.fineart_lerobot_dataset import FineArtLeRobotDataset

        return FineArtLeRobotDataset(
            arm_placement=data_config.fineart_arm_placement,
            **dataset_kwargs,
        )

    if data_config.lerobot_dataset_class == "hifi_umi":
        from optimist_data.hifi_umi_lerobot_dataset import HifiUmiLeRobotDataset

        return HifiUmiLeRobotDataset(
            gripper_axes=data_config.hifi_umi_gripper_axes,
            **dataset_kwargs,
        )

    if data_config.lerobot_dataset_class == "human_1m":
        from optimist_data.human_1m_lerobot_dataset import Human1mLeRobotDataset

        return Human1mLeRobotDataset(**dataset_kwargs)

    if data_config.lerobot_dataset_class == "hy_embodied":
        from optimist_data.hy_embodied_lerobot_dataset import HyEmbodiedLeRobotDataset

        return HyEmbodiedLeRobotDataset(**dataset_kwargs)

    if data_config.lerobot_dataset_class == "openneodata_umi":
        from optimist_data.openneodata_umi_lerobot_dataset import OpenNeoDataUmiLeRobotDataset

        return OpenNeoDataUmiLeRobotDataset(**dataset_kwargs)

    if data_config.lerobot_dataset_class == "openneodata_single":
        from optimist_data.openneodata_single_lerobot_dataset import OpenNeoDataSingleArmLeRobotDataset

        return OpenNeoDataSingleArmLeRobotDataset(**dataset_kwargs)

    if data_config.lerobot_dataset_class == "droid":
        from optimist_data.droid_lerobot_dataset import DroidLeRobotDataset

        return DroidLeRobotDataset(**dataset_kwargs)

    raise ValueError(
        f"Unknown lerobot_dataset_class {data_config.lerobot_dataset_class!r}. "
        "Supported: 'robocoin', 'agibot_world', 'agibot_beta', "
        "'molmo_yam', 'xarm', 'robomind2', 'realsource', 'fineart', 'hifi_umi', "
        "'human_1m', 'hy_embodied', 'openneodata_umi', 'openneodata_single', 'droid', "
        "'joint'."
    )


def normalize_and_clip_transforms(
    data_config: _config_core.DataConfig, *, norm_stats: dict[str, _normalize.NormStats] | None
) -> list[_transforms.DataTransformFn]:
    """The normalization and clipping stage of the input pipeline, exactly as the training loader applies it.

    Tools that need the loader's normalized values without running its repack or data transforms (e.g. the
    expert-proprio statistics pass) build this stage from here so they cannot drift from the loader.
    """
    stage: list[_transforms.DataTransformFn] = [
        _transforms.Normalize(
            norm_stats,
            per_dataset_norm_stats=data_config.per_dataset_norm_stats,
            use_quantiles=data_config.use_quantile_norm,
            skip_dims=data_config.skip_norm_mask,
            action_history_steps=data_config.action_history_steps,
            quantile_scale_floor=data_config.quantile_scale_floor,
        )
    ]
    if data_config.clip_normalized_bounds:
        stage.append(_transforms.Clip(data_config.clip_normalized_bounds))
    return stage


def _input_transforms(
    data_config: _config_core.DataConfig,
    *,
    skip_norm_stats: bool,
) -> list[_transforms.DataTransformFn]:
    norm_stats: dict[str, _normalize.NormStats] | None = None
    per_dataset_norm_stats = data_config.per_dataset_norm_stats

    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None and per_dataset_norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    transforms = [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs]
    transforms.extend(normalize_and_clip_transforms(data_config, norm_stats=norm_stats))
    transforms.extend(data_config.model_transforms.inputs)
    return transforms


def transform_dataset(
    dataset: Dataset,
    data_config: _config_core.DataConfig,
    *,
    skip_norm_stats: bool = False,
) -> Dataset:
    """Transform a random-access dataset."""

    return TransformedDataset(dataset, _input_transforms(data_config, skip_norm_stats=skip_norm_stats))


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config_core.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    return IterableTransformedDataset(
        dataset,
        _input_transforms(data_config, skip_norm_stats=skip_norm_stats),
        is_batched=is_batched,
    )


@dataclasses.dataclass(frozen=True)
class TrajectoryDecodeStride:
    """Decode-time cap/stride for full-trajectory validation (mirrors the post-decode
    truncation+striding so a long episode is never materialized in full host RAM)."""

    max_trajectory_frames: int | None = None
    prediction_stride: int = 1
    long_trajectory_threshold: int | None = None
    long_trajectory_stride: int | None = None


def create_validation_dataset(
    data_config: _config_core.DataConfig,
    action_horizon: int,
    num_val_trajectories: int,
    *,
    max_starts_per_trajectory: int | None = None,
    include_images: bool = True,
    trajectory_decode_stride: TrajectoryDecodeStride | None = None,
) -> torch.utils.data.IterableDataset | None:
    """Create a LeRobot validation dataset.

    By default yields full-trajectory dicts (every frame decoded) suitable for
    value-plot validation. When `max_starts_per_trajectory` is set, yields one
    1-frame "trajectory" dict per `(trajectory, start)` pair so the loader only
    decodes the image_views actually consumed by
    `generate_joint_video_validation_logs`; per-trajectory memory peak drops by
    factor `traj_len / max_starts_per_trajectory`. Sample-mode dicts carry
    `_validation_traj_idx` / `_validation_is_last_sample` metadata so the
    consumer can group consecutive samples back into one wandb video.

    `trajectory_decode_stride` (full-trajectory mode only) decimates frames at
    decode time so long episodes never materialize in full host RAM; the yielded
    trajectory is already capped/strided and needs no further striding.

    Returns None if no LeRobot dataset is configured or `num_val_trajectories=0`.
    """
    if num_val_trajectories == 0:
        logging.info("num_val_trajectories=0, skipping validation")
        return None
    if data_config.lerobot_dataset_class is None:
        return None

    base_dataset = create_lerobot_rl_dataset(
        data_config,
        action_horizon=action_horizon,
        include_images=include_images,
    )

    class _ValidationIterable(torch.utils.data.IterableDataset):
        def __init__(
            self,
            src: lerobot_rl_dataset.BaseLeRobotRlDataset,
            max_trajectories: int,
            max_starts_per_trajectory: int | None,
            decode_stride: TrajectoryDecodeStride | None,
        ) -> None:
            self._src = src
            self._max_trajectories = max_trajectories
            self._max_starts_per_trajectory = max_starts_per_trajectory
            self._decode_stride = decode_stride

        def __iter__(self):
            if self._max_starts_per_trajectory is None:
                decode_stride = self._decode_stride or TrajectoryDecodeStride()
                return iter(
                    self._src.iter_trajectories(
                        self._max_trajectories,
                        max_trajectory_frames=decode_stride.max_trajectory_frames,
                        prediction_stride=decode_stride.prediction_stride,
                        long_trajectory_threshold=decode_stride.long_trajectory_threshold,
                        long_trajectory_stride=decode_stride.long_trajectory_stride,
                    )
                )
            return iter(
                self._src.iter_validation_samples(
                    self._max_trajectories,
                    self._max_starts_per_trajectory,
                )
            )

        def __len__(self) -> int:
            # The requested trajectory cap, for startup logging only: a small split yields fewer,
            # and a joint source can yield more after per-sub rounding of the cap.
            return self._max_trajectories

    iterable = _ValidationIterable(
        base_dataset, num_val_trajectories, max_starts_per_trajectory, trajectory_decode_stride
    )
    return transform_iterable_dataset(
        iterable,
        data_config,
        is_batched=True,
    )


@dataclasses.dataclass(frozen=True)
class ValidationDatasetSet:
    """Pair of validation loaders for one split.

    `value` yields full per-trajectory dicts (every frame decoded) for
    value-plot validation. `video_samples` yields per-(trajectory, start)
    one-frame dicts (sparse decode) for joint video-grid validation.
    Either or both may be None depending on the requested ValidationMode
    and whether the data_config exposes a LeRobot dataset class.
    """

    value: torch.utils.data.IterableDataset | None
    video_samples: torch.utils.data.IterableDataset | None


def build_validation_datasets(
    data_config: _config_core.DataConfig,
    *,
    action_horizon: int,
    num_trajectories: int,
    mode: _config_core.ValidationMode,
    include_images: bool = True,
    max_starts_per_trajectory: int = 3,
    value_decode_stride: TrajectoryDecodeStride | None = None,
    expert_video_conditioning: str = "none",
) -> ValidationDatasetSet:
    """Build value and/or video-sample validation loaders per ValidationMode.

    Handles the four-way (mode x split) gating in one place, plus coherence guards for
    joint video-prediction value models — `expert_video_conditioning` is the value model's
    field (non-video models pass "none" and are untouched):

    - The value dataset needs `observation_video` decoded on every forward whenever the
      model is a joint video-prediction value model — `JointVideoModel
      .compute_value` requires it unconditionally, for every `expert_video_conditioning`
      mode (`data_config.image_views` carrying an `observation_video` view is exactly the
      signal that this is such a model; non-joint value configs never set that view). A
      `dataset_t0` model additionally needs the future-frame side of its conditioning, an
      on-the-fly VAE encode of `prediction_video`, which also needs images decoded. `include_images` passes straight through to the value dataset;
      `value_decode_stride` is what keeps long episodes within host RAM instead of skipping
      decode. If the caller explicitly passes `include_images=False` for one of these
      video-conditioned models anyway, there is no coherent forward left to build, so this
      raises instead of building a dataset whose value forward would fail deep inside
      `_compute_value` / `compute_value` at the first validation boundary.
    - The video-samples dataset requires a ground-truth source, a `prediction_video` image
      view. Whether a source exists is a property of the config, not of the data
      actually reachable through it, so this is a config-time guarantee: it fires whenever
      `mode` requests video validation and `data_config` has no such view, even for a
      `DataConfig` (e.g. an inference-only factory) whose dataset would have built to nothing
      anyway. `value_decode_stride` decimates the value loader's frames at decode time so long
      episodes stay within host RAM.
    """
    if mode == "disabled" or num_trajectories == 0:
        return ValidationDatasetSet(value=None, video_samples=None)

    needs_value = mode in ("value_and_video", "value_only")
    needs_video = mode in ("value_and_video", "video_only")
    is_dataset_t0 = expert_video_conditioning == "dataset_t0"
    value_forward_needs_observation_video = any(
        view.output_key == "observation_video" for view in data_config.image_views
    )

    value_ds = None
    if needs_value:
        if is_dataset_t0 and not include_images:
            raise ValueError(
                "Value validation for expert_video_conditioning='dataset_t0' models needs the value "
                "dataset's images decoded: 'observation_video' feeds the model's obs-token stream on "
                "every forward, and 'prediction_video' feeds "
                f"the on-the-fly VAE-encode fallback in `_compute_value`. Got include_images={include_images!r}, "
                "which disables decoding entirely; pass include_images=True or disable value validation "
                "for this model."
            )
        if value_forward_needs_observation_video and not is_dataset_t0 and not include_images:
            raise ValueError(
                "Value validation for this joint video-prediction value model needs the value dataset's "
                "'observation_video' decoded: `compute_value` requires it unconditionally, for every "
                f"expert_video_conditioning mode. Got include_images={include_images!r}, which disables "
                "decoding entirely; pass include_images=True or disable value validation for this model."
            )
        value_ds = create_validation_dataset(
            data_config,
            action_horizon,
            num_trajectories,
            include_images=include_images,
            trajectory_decode_stride=value_decode_stride,
        )

    video_ds = None
    if needs_video:
        if not any(view.output_key == "prediction_video" for view in data_config.image_views):
            raise ValueError(
                f"validation_mode={mode!r} requests video validation, but this data config has no "
                "'prediction_video' image view (DataConfig.image_views), so video validation has no ground "
                "truth. Set validation_mode='value_only' or add the view."
            )
        video_ds = create_validation_dataset(
            data_config,
            action_horizon,
            num_trajectories,
            max_starts_per_trajectory=max_starts_per_trajectory,
            include_images=include_images,
        )

    return ValidationDatasetSet(value=value_ds, video_samples=video_ds)


_WORKER_MALLOC_ARENA_MAX = 4
_WORKER_MALLOC_THRESHOLD_BYTES = 1024**2


def _ld_preload_without_tcmalloc(ld_preload: str) -> str:
    """Return an `LD_PRELOAD` value without its tcmalloc libraries; the loader splits entries on colons or spaces."""
    entries = ld_preload.replace(":", " ").split()
    return ":".join(entry for entry in entries if "tcmalloc" not in os.path.basename(entry))


def _configure_worker_allocator() -> None:
    """Have subsequently spawned workers allocate with glibc malloc, tuned to give large buffers back.

    TPU VM images preload tcmalloc into every process through `LD_PRELOAD` in /etc/environment. A worker builds a
    batch from per-sample buffers of tens of megabytes, copies them into one array in `_collate_fn` and holds float32
    temporaries, which leaves a heap high-water mark of about 13 GB that tcmalloc keeps instead of returning to the
    operating system. A probe of such a worker under glibc peaked at 11.3 to 11.8 GB and fell to 5.4 to 5.6 GB after
    `malloc_trim`. The glibc settings below make it hand freed memory back without that call:

    - `MALLOC_MMAP_THRESHOLD_` sends buffers of this size and above to `mmap`, which `free` unmaps. Setting it also
      stops glibc from raising the threshold after the first large free, which would otherwise move later batches
      onto a heap that is never returned.
    - `MALLOC_TRIM_THRESHOLD_` trims the heap top whenever this much of it is free, and likewise stops glibc from
      adapting the value.
    - `MALLOC_ARENA_MAX` bounds the per-thread arenas that each hold freed memory of their own.

    Only processes started afterwards are affected: `LD_PRELOAD` takes effect when a process starts, tcmalloc ignores
    the glibc variables, and so this process keeps the allocator it started with. Every later child of this process
    inherits the change, not only DataLoader workers. A launcher can override a glibc setting by exporting it first.
    """
    ld_preload = os.environ.get("LD_PRELOAD")
    if ld_preload is None or not any(
        "tcmalloc" in os.path.basename(entry) for entry in ld_preload.replace(":", " ").split()
    ):
        return
    remaining_ld_preload = _ld_preload_without_tcmalloc(ld_preload)
    if remaining_ld_preload:
        os.environ["LD_PRELOAD"] = remaining_ld_preload
    else:
        del os.environ["LD_PRELOAD"]
    os.environ.setdefault("MALLOC_ARENA_MAX", str(_WORKER_MALLOC_ARENA_MAX))
    os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", str(_WORKER_MALLOC_THRESHOLD_BYTES))
    os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", str(_WORKER_MALLOC_THRESHOLD_BYTES))


def configure_worker_environment(*, num_workers: int, tpu_run: bool) -> None:
    """Configure the environment inherited by subsequently spawned DataLoader workers.

    The main process must initialize its accelerator-backed JAX state before this runs, and
    `iter(data_loader)` must run afterward; setting `JAX_PLATFORMS` earlier would also constrain the main process.

    Multi-host TPU runs also limit each worker's CPUs and share tensors through files. Whenever tcmalloc is preloaded,
    as on TPU VM images whether or not the run spans hosts, the workers swap it for tuned glibc malloc (see
    `_configure_worker_allocator`); processes without a preloaded tcmalloc keep the environment they started with.
    """
    if num_workers <= 0:
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    if tpu_run:
        os.environ.setdefault("OPTIMIST_DATALOADER_WORKER_CPU_COUNT", "4")
        os.environ.setdefault("OPTIMIST_DATALOADER_SHARING_STRATEGY", "file_system")
    _configure_worker_allocator()


def _lerobot_shared_array_leaves(
    dataset: "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset",
) -> tuple["lerobot_rl_dataset.BaseLeRobotRlDataset", ...]:
    if isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset):
        return (dataset,)
    from optimist_data import joint_lerobot_dataset

    if not isinstance(dataset, joint_lerobot_dataset.JointLeRobotDataset):
        raise TypeError(f"Unsupported LeRobot dataset cache type {type(dataset).__name__}.")
    return dataset.sub_datasets


def _load_lerobot_dataset_cache_descriptor(
    descriptor_path: pathlib.Path,
) -> "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset":
    with descriptor_path.open("rb") as file:
        dataset = pickle.load(file)
    # Rejects a descriptor that unpickles to an unsupported dataset type.
    _lerobot_shared_array_leaves(dataset)
    return dataset


def _lerobot_dataset_cache_array_names(entry_directory: pathlib.Path | epath.Path) -> list[str]:
    """Return the shared-array file names (`arrays-NNN.bin`) of a cache entry, sorted."""
    return sorted(
        path.name
        for path in entry_directory.iterdir()
        if path.name.startswith("arrays-") and path.name.endswith(".bin")
    )


def _download_lerobot_dataset_cache_entry(mirror_entry: epath.Path, entry_directory: pathlib.Path) -> bool:
    """Copy a mirrored cache entry into `entry_directory`; False when the mirror holds no complete entry.

    The mirror receives the descriptor last, so its presence marks a complete entry. It is also copied last
    here, so a local descriptor never refers to array files that are still missing.
    """
    mirror_descriptor = mirror_entry / _LEROBOT_DATASET_CACHE_DESCRIPTOR_NAME
    if not mirror_descriptor.exists():
        return False
    for name in [*_lerobot_dataset_cache_array_names(mirror_entry), mirror_descriptor.name]:
        temporary_path = entry_directory / f".{name}.{uuid.uuid4().hex}.partial"
        try:
            with (mirror_entry / name).open("rb") as source, temporary_path.open("xb") as destination:
                shutil.copyfileobj(source, destination, _LEROBOT_DATASET_CACHE_COPY_CHUNK_BYTES)
            temporary_path.replace(entry_directory / name)
        finally:
            temporary_path.unlink(missing_ok=True)
    return True


def _upload_lerobot_dataset_cache_entry(entry_directory: pathlib.Path, mirror_entry: epath.Path) -> None:
    """Copy a locally published cache entry to the mirror, descriptor last."""
    mirror_entry.mkdir(parents=True, exist_ok=True)
    for name in [*_lerobot_dataset_cache_array_names(entry_directory), _LEROBOT_DATASET_CACHE_DESCRIPTOR_NAME]:
        with (entry_directory / name).open("rb") as source, (mirror_entry / name).open("wb") as destination:
            shutil.copyfileobj(source, destination, _LEROBOT_DATASET_CACHE_COPY_CHUNK_BYTES)


def _load_or_build_lerobot_dataset_cache(
    cache_directory: pathlib.Path,
    *,
    cache_key: str,
    build: Callable[[], "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset"],
    mirror_directory: epath.Path | None = None,
) -> "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset":
    """Load a host-local descriptor or atomically publish one with persistent mmap paths.

    With `mirror_directory`, a host missing the entry downloads it from the mirror before building, and a host
    that builds it uploads it afterwards. The rolling-fragment caller derives `cache_key` from the host's plan,
    so a recreated host restores its own entry. Descriptors store absolute array paths, so a mirrored entry is
    valid only on hosts using its builder's `cache_directory` path. Because a descriptor's presence marks a
    complete entry, the mirror must expose each file only once it is fully written, as gs:// objects are.
    """
    if len(cache_key) != 64 or any(character not in "0123456789abcdef" for character in cache_key):
        raise ValueError("LeRobot dataset cache key must be a lowercase SHA-256 digest.")
    entry_directory = cache_directory / f"v{_LEROBOT_DATASET_CACHE_VERSION}-{cache_key}"
    descriptor_path = entry_directory / _LEROBOT_DATASET_CACHE_DESCRIPTOR_NAME
    if descriptor_path.is_file():
        dataset = _load_lerobot_dataset_cache_descriptor(descriptor_path)
        logging.info("Loaded persistent LeRobot dataset cache %s.", descriptor_path)
        return dataset

    entry_directory.mkdir(parents=True, exist_ok=True)
    with filelock.FileLock(entry_directory / "build.lock"):
        if descriptor_path.is_file():
            dataset = _load_lerobot_dataset_cache_descriptor(descriptor_path)
            logging.info("Loaded persistent LeRobot dataset cache %s after waiting for its builder.", descriptor_path)
            return dataset

        mirror_entry = None if mirror_directory is None else mirror_directory / entry_directory.name
        if mirror_entry is not None and _download_lerobot_dataset_cache_entry(mirror_entry, entry_directory):
            dataset = _load_lerobot_dataset_cache_descriptor(descriptor_path)
            logging.info("Loaded persistent LeRobot dataset cache %s from mirror %s.", descriptor_path, mirror_entry)
            return dataset

        dataset = build()
        base_datasets = _lerobot_shared_array_leaves(dataset)
        for dataset_index, base_dataset in enumerate(base_datasets):
            base_dataset.set_persistent_shared_array_path(str(entry_directory / f"arrays-{dataset_index:03d}.bin"))
        temporary_descriptor = entry_directory / f".dataset.{uuid.uuid4().hex}.partial"
        try:
            with temporary_descriptor.open("xb") as file:
                pickle.dump(dataset, file, protocol=pickle.HIGHEST_PROTOCOL)
            temporary_descriptor.replace(descriptor_path)
        finally:
            temporary_descriptor.unlink(missing_ok=True)
        logging.info(
            "Built persistent LeRobot dataset cache %s with %d shared-array file(s).",
            descriptor_path,
            len(base_datasets),
        )
        if mirror_entry is not None:
            _upload_lerobot_dataset_cache_entry(entry_directory, mirror_entry)
            logging.info("Uploaded persistent LeRobot dataset cache %s to mirror %s.", descriptor_path, mirror_entry)
        return dataset


def create_lerobot_rl_data_loader(
    data_config: _config_core.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    include_images: bool = True,
    num_batches: int | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    seed: int = 0,
    joint_sampler_without_replacement: bool = False,
    joint_sampler_batches_consumed: int = 0,
    rolling_fragment_sampling: rolling_fragment_loader.RollingFragmentSamplingSpec | None = None,
    shared_array_directory: str | None = None,
    shared_array_minimum_free_bytes: int = 0,
    dataset_cache_directory: str | None = None,
    dataset_cache_mirror: str | None = None,
    worker_batch_size: int | None = None,
) -> DataLoader[TrainingBatch]:
    """Create a LeRobot-format RL loader from a random-access Torch dataset.

    `TorchDataLoader` handles shuffling and sharding, then emits JAX batches.

    `rolling_fragment_sampling` replaces ordinary shuffling with exact leased samples backed by
    the catalog's materialized assets.
    """

    def build_base_dataset() -> "lerobot_rl_dataset.BaseLeRobotRlDataset | JointLeRobotDataset":
        return create_lerobot_rl_dataset(
            data_config,
            action_horizon,
            include_images=include_images,
            verify_composite_paths=rolling_fragment_sampling is None,
            preselected_start_frames_by_source=(
                None if rolling_fragment_sampling is None else rolling_fragment_sampling.eligible_start_frames_by_source
            ),
            shared_array_directory=shared_array_directory,
            shared_array_minimum_free_bytes=shared_array_minimum_free_bytes,
        )

    dataset_cache_key = None if rolling_fragment_sampling is None else rolling_fragment_sampling.dataset_cache_key
    if dataset_cache_directory is None or dataset_cache_key is None:
        base_dataset = build_base_dataset()
    else:
        base_dataset = _load_or_build_lerobot_dataset_cache(
            pathlib.Path(dataset_cache_directory).expanduser(),
            cache_key=dataset_cache_key,
            build=build_base_dataset,
            mirror_directory=None if dataset_cache_mirror is None else epath.Path(dataset_cache_mirror),
        )
    dataset = transform_dataset(base_dataset, data_config, skip_norm_stats=skip_norm_stats)

    # JointLeRobotDataset exposes `make_sampler(num_samples, seed)` which builds
    # a two-stage balanced sampler (sub-then-local) that bypasses
    # torch.multinomial's 2^24 category cap. `transform_dataset` wraps in
    # `TransformedDataset` which preserves `__len__` / `__getitem__`, so the
    # sampler's global indices still resolve correctly through the wrapper.
    joint_sampler_factory = getattr(base_dataset, "make_sampler", None)

    sampler = None
    drop_last = None
    dataset_size_override = None
    if rolling_fragment_sampling is not None:
        transition_index = rolling_fragment_loader.TransitionIndex(
            base_dataset, eligible_start_frames_by_source=rolling_fragment_sampling.eligible_start_frames_by_source
        )
        dataset = rolling_fragment_loader.LeasedDataset(
            dataset,
            fragment_cache_root=rolling_fragment_sampling.fragment_cache_root,
        )
        sampler = rolling_fragment_loader.FragmentSampler(
            rolling_fragment_sampling.lease_source,
            transition_index,
            num_samples=rolling_fragment_sampling.num_samples,
        )
        dataset_size_override = rolling_fragment_sampling.num_samples
    local_batch_size = batch_size // jax.process_count()
    if sampler is None and joint_sampler_factory is not None and shuffle:
        # Per-process sampler: each JAX process draws its own stream from a
        # process-specific seed. `num_samples=len(dataset)` sets the per-epoch
        # length. Default is the balanced with-replacement sampler (each draw
        # independent, honouring mixing weights); without_replacement swaps in a
        # permutation that visits each index once per epoch and ignores the weights.
        seed_offset = jax.process_index() if jax.process_count() > 1 else 0
        sampler = joint_sampler_factory(
            num_samples=len(dataset),
            seed=int(seed + seed_offset),
            without_replacement=joint_sampler_without_replacement,
        )
        # Metrics count the full epoch even when the first iterator yields only the suffix after a restart.
        dataset_size_override = len(dataset)
        if joint_sampler_batches_consumed:
            sampler.resume_after_batches(joint_sampler_batches_consumed, local_batch_size=local_batch_size)
        # Every host's full pass yields `len(dataset)` indices, so a host whose length is not a multiple of the
        # local batch size would end its epoch with a short batch that cannot be sharded across processes.
        drop_last = True
        sampler_kind = "permutation (no replacement)" if joint_sampler_without_replacement else "balanced"
        logging.info(
            f"LeRobot RL joint loader: {sampler_kind} sampler armed (num_samples={len(dataset)}, process={seed_offset})"
        )

    logging.info(f"LeRobot RL local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=sharding,
        shuffle=(sampler is None and shuffle),
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        seed=seed,
        drop_last=drop_last,
        worker_batch_size=worker_batch_size,
    )
    return DataLoaderImpl(data_config, data_loader, dataset_size=dataset_size_override)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int | None,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        batch_sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        seed: int = 0,
        drop_last: bool | None = None,
        worker_batch_size: int | None = None,
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process. Can be None if using custom sampler/batching.
            worker_batch_size: Samples per batch a worker assembles, dividing `local_batch_size`; consecutive
                worker batches are concatenated into each yielded batch. Workers hold their finished batches
                in shared memory, so a smaller worker batch bounds that memory independently of the yielded
                batch. None assembles whole local batches.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        # Multi-host sharding: wrap the dataset in a DistributedSampler so each JAX
        # process sees a disjoint slice. Callers that supply their own sampler are
        # responsible for sharding themselves.
        process_count = jax.process_count()
        process_index = jax.process_index()
        if process_count > 1 and sampler is None and batch_sampler is None:
            if not hasattr(dataset, "__len__"):
                raise ValueError("Multi-host data loading requires a map-style Dataset with __len__.")
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=process_count,
                rank=process_index,
                shuffle=shuffle,
                seed=seed,
                drop_last=True,
            )
            shuffle = False
        elif process_count > 1:
            logging.info(
                f"TorchDataLoader: process {process_index}/{process_count} using caller-supplied "
                f"{'batch_sampler' if batch_sampler is not None else 'sampler'} (no auto DistributedSampler)."
            )

        self._distributed_sampler = (
            sampler if isinstance(sampler, torch.utils.data.distributed.DistributedSampler) else None
        )
        self._lease_acknowledger = sampler if callable(getattr(sampler, "acknowledge", None)) else None
        self._pending_lease_ids: tuple[str, ...] = ()

        if local_batch_size is not None:
            # A rolling epoch may issue several leases for one eligible frame.
            batch_source = sampler if isinstance(sampler, rolling_fragment_loader.FragmentSampler) else dataset
            if len(batch_source) < local_batch_size:
                raise ValueError(
                    f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(batch_source)})."
                )
        if worker_batch_size is not None:
            if local_batch_size is None or batch_sampler is not None:
                raise ValueError("worker_batch_size requires a local_batch_size and no batch_sampler.")
            if worker_batch_size <= 0 or local_batch_size % worker_batch_size:
                raise ValueError(
                    f"worker_batch_size {worker_batch_size} must be positive and divide the local batch size "
                    f"{local_batch_size}."
                )
        self._worker_batches_per_batch = 1 if worker_batch_size is None else local_batch_size // worker_batch_size

        self._sharding = sharding
        if sharding is None:
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        multiprocessing_context = WORKER_SPAWN_CONTEXT if num_workers > 0 else None

        generator = torch.Generator()
        generator.manual_seed(seed)

        # A vectorized dataset receives batch indices and performs its own collation.
        should_collate = (local_batch_size is not None) or (batch_sampler is not None)

        # Spawning pickles the dataset separately for each worker; `_PickledOnceForWorkers` pickles it once
        # for all of them. The wrapper is map-style, so iterable datasets pass through unwrapped.
        self._pickled_once_dataset = (
            _PickledOnceForWorkers(dataset)
            if num_workers > 0 and not isinstance(dataset, torch.utils.data.IterableDataset)
            else None
        )
        loader_kwargs = {
            "dataset": dataset if self._pickled_once_dataset is None else self._pickled_once_dataset,
            "num_workers": num_workers,
            "persistent_workers": num_workers > 0,
            "multiprocessing_context": multiprocessing_context,
            "generator": generator,
            "collate_fn": _collate_fn if should_collate else lambda x: x,
            "worker_init_fn": _worker_init_fn,
        }
        if num_workers > 0:
            # PyTorch's DataLoader rejects `prefetch_factor` when num_workers=0.
            loader_kwargs["prefetch_factor"] = prefetch_factor

        if batch_sampler is not None:
            loader_kwargs["batch_sampler"] = batch_sampler
        else:
            loader_kwargs["batch_size"] = local_batch_size if worker_batch_size is None else worker_batch_size
            loader_kwargs["shuffle"] = shuffle if sampler is None else False
            loader_kwargs["sampler"] = sampler
            if drop_last is not None:
                # An explicit value wins. The joint-dataset sampler path forces True so per-host length
                # differences never yield a partial batch across the process-local sharding boundary.
                loader_kwargs["drop_last"] = drop_last
            else:
                # Without an explicit `drop_last`, drop the trailing partial batch only when there is no
                # external sampler or under a DistributedSampler, so hosts yield the same number of batches
                # and the outer JAX process-local sharding stays in sync. Any other external sampler keeps
                # the partial batch unless its caller passes `drop_last=True`.
                loader_kwargs["drop_last"] = sampler is None or self._distributed_sampler is not None

        self._data_loader = torch.utils.data.DataLoader(**loader_kwargs)

    @property
    def dataset_size(self) -> int:
        """Return the number of samples assigned to this process."""
        return len(self._data_loader.sampler)

    def __iter__(self):
        num_items = 0
        epoch = 0
        while True:
            if self._distributed_sampler is not None:
                self._distributed_sampler.set_epoch(epoch)
            data_iter = iter(self._data_loader)
            if self._pickled_once_dataset is not None:
                # Creating the first iterator spawned the persistent workers.
                self._pickled_once_dataset.release_pickled_dataset()
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                worker_batches = []
                lease_ids = ()
                for _ in range(self._worker_batches_per_batch):
                    try:
                        worker_batch = next(data_iter)
                    except StopIteration:
                        break
                    if isinstance(worker_batch, dict) and "_fragment_lease_id" in worker_batch:
                        lease_ids += tuple(
                            str(lease_id)
                            for lease_id in np.asarray(worker_batch.pop("_fragment_lease_id"))
                            if str(lease_id)
                        )
                        worker_batch.pop("_fragment_id", None)
                    worker_batches.append(worker_batch)
                if len(worker_batches) < self._worker_batches_per_batch:
                    # The epoch ended inside a batch: drop the partial batch like a trailing partial batch,
                    # releasing its leases, and start over.
                    self._pending_lease_ids = lease_ids
                    self.acknowledge_consumed_batch()
                    break
                num_items += 1
                batch = worker_batches[0] if len(worker_batches) == 1 else _concatenate_batches(worker_batches)
                if self._sharding is not None:
                    # Collated leaves arrive as torch tensors (in shared memory unless concatenated from
                    # worker batches); view them back as numpy before sharding (zero-copy, see `_collate_fn`).
                    batch = jax.tree.map(_tensor_to_numpy, batch)
                    # JAX can't shard numpy string/bytes arrays — they're upstream
                    # identifiers (prompt, dataset_id) that downstream transforms
                    # already consumed. Drop them before sharding.
                    if isinstance(batch, dict):
                        batch = {k: v for k, v in batch.items() if _is_numeric_array(v)}
                    output_batch = jax.tree.map(
                        lambda x: jax.make_array_from_process_local_data(self._sharding, x),
                        batch,
                    )
                else:
                    output_batch = jax.tree.map(torch.as_tensor, batch)
                if self._pending_lease_ids:
                    raise RuntimeError("A new fragment batch was yielded before the previous batch was acknowledged.")
                self._pending_lease_ids = lease_ids
                try:
                    yield output_batch
                finally:
                    self.acknowledge_consumed_batch()
            epoch += 1

    def acknowledge_consumed_batch(self) -> None:
        """Release the pending batch's leases once; repeated calls before the next yield are no-ops."""
        if not self._pending_lease_ids:
            return
        if self._lease_acknowledger is None:
            raise RuntimeError("Fragment lease metadata reached a loader without an acknowledger.")
        lease_ids = self._pending_lease_ids
        self._pending_lease_ids = ()
        self._lease_acknowledger.acknowledge(lease_ids)

    def close(self) -> None:
        """Release pending leases and stop persistent PyTorch worker processes.

        PyTorch caches the multiprocessing iterator when ``persistent_workers`` is enabled,
        but exposes no public shutdown method on ``DataLoader``. Explicitly shutting down
        that cached iterator also terminates the associated resource-tracker process.
        """
        acknowledge_error = None
        try:
            self.acknowledge_consumed_batch()
        except BaseException as error:
            acknowledge_error = error

        data_iterator = getattr(self._data_loader, "_iterator", None)
        if data_iterator is not None:
            try:
                vars(type(data_iterator))["_shutdown_workers"](data_iterator)
            except BaseException:
                if acknowledge_error is None:
                    raise
                logging.exception("Worker shutdown also failed while releasing a pending fragment lease.")
            finally:
                vars(self._data_loader)["_iterator"] = None
        if acknowledge_error is not None:
            raise acknowledge_error


_BFLOAT16_NUMPY_DTYPE = np.dtype(ml_dtypes.bfloat16)


def _collate_fn(items: Sequence[at.PyTree]) -> at.PyTree:
    """Collate batch elements into tensors, retaining unsupported leaves as NumPy arrays.

    With worker processes, Torch tensors travel to the main process through Torch's shared-memory
    reduction: the worker copies once into shared memory and the main process receives a handle.
    NumPy arrays instead get fully pickled through a pipe and deserialized on the main process's
    single thread; for multi-hundred-MB latent batches, that serial unpickle dominates the whole
    training step. `bfloat16` (an ml_dtypes NumPy dtype that `torch.from_numpy` rejects) is transported
    via a bit-preserving uint16 view; the main process restores it in `_tensor_to_numpy`. Unsupported
    leaves such as prompt strings and dataset IDs are tiny and stay NumPy arrays.
    """

    def _stack_leaves(*leaves: object) -> torch.Tensor | np.ndarray:
        # Convert to numpy first since some of the incoming elements may be JAX arrays.
        stacked = np.stack([np.asarray(leaf) for leaf in leaves], axis=0)
        if stacked.dtype == _BFLOAT16_NUMPY_DTYPE:
            return torch.from_numpy(stacked.view(np.uint16)).view(torch.bfloat16)
        if stacked.dtype.kind in "biuf":  # bool/int/uint/float — dtypes torch can ingest directly.
            return torch.from_numpy(stacked)
        return stacked

    return jax.tree.map(_stack_leaves, *items)


def _tensor_to_numpy[T](value: torch.Tensor | T) -> np.ndarray | T:
    """Zero-copy view of a collated torch tensor as numpy (inverse of `_collate_fn`'s transport)."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            return value.view(torch.uint16).numpy().view(_BFLOAT16_NUMPY_DTYPE)
        return value.numpy()
    return value


def _concatenate_batches(batches: Sequence[at.PyTree]) -> at.PyTree:
    """Concatenate `_collate_fn` outputs along the batch axis, leaf by leaf."""

    def concatenate(*leaves: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(leaves[0], torch.Tensor):
            return torch.cat(leaves)
        return np.concatenate(leaves)

    return jax.tree.map(concatenate, *batches)


def _assigned_worker_cpus(worker_id: int) -> set[int] | None:
    """Return this worker's cyclic slice of the process CPU-affinity mask."""
    worker_cpu_count = os.environ.get("OPTIMIST_DATALOADER_WORKER_CPU_COUNT")
    if worker_cpu_count is None or not hasattr(os, "sched_getaffinity"):
        return None

    requested_cpu_count = int(worker_cpu_count)
    if requested_cpu_count <= 0:
        raise ValueError("OPTIMIST_DATALOADER_WORKER_CPU_COUNT must be positive.")
    available_cpus = sorted(os.sched_getaffinity(0))
    assigned_cpu_count = min(requested_cpu_count, len(available_cpus))
    first_cpu_index = worker_id * assigned_cpu_count % len(available_cpus)
    return {available_cpus[(first_cpu_index + offset) % len(available_cpus)] for offset in range(assigned_cpu_count)}


class _WorkerSpawnProcess(_multiprocessing_context.SpawnProcess):
    """A spawned DataLoader worker that exits the way a forked child does, without interpreter finalization.

    A stopping PyTorch worker abandons its unsent results (`cancel_join_thread`), so the result
    queue's feeder thread can still be pickling a batch's tensors when the worker returns. Full
    finalization then has CPython 3.12 unwind that daemon thread with `pthread_exit` through
    libtorch's C++ frames, which calls `std::terminate`: the worker dies with SIGABRT, and the parent
    raises "DataLoader worker ... is killed by signal: Aborted" from `close()`. When CPython's
    private `BaseProcess._bootstrap` returns, it has already run multiprocessing's finalizers, joined
    non-daemon threads and flushed stdio. `os._exit` then skips the rest of interpreter finalization,
    including atexit handlers registered in the worker and the daemon-thread unwinding that aborts;
    the abandoned results were never going to be read.
    """

    def _bootstrap(self, parent_sentinel: int | None = None) -> NoReturn:
        os._exit(super()._bootstrap(parent_sentinel))


class _WorkerSpawnContext(_multiprocessing_context.SpawnContext):
    Process = _WorkerSpawnProcess


# Largest total torch storage a dataset may hold and still be pickled once for every worker; each worker
# then receives its own copy of those bytes instead of a shared-memory handle.
_MAX_STORAGE_BYTES_COPIED_PER_WORKER = 16 * 1024**2


class _StorageCopyLimitExceededError(Exception):
    """Raised when a dataset's torch storages are too large to copy into every worker."""


class _ProcessIndependentPickler(_multiprocessing_reduction.ForkingPickler):
    """Pickles like spawn does, except that torch storages are copied by value.

    Under the parent's default `file_descriptor` sharing strategy, spawn shares a torch storage through a
    descriptor duplicated for the one child being launched, so those bytes cannot be unpickled by another
    worker. Copying is bounded by
    `_MAX_STORAGE_BYTES_COPIED_PER_WORKER`; past it, pickling raises `_StorageCopyLimitExceededError`.
    """

    def __init__(self, file: io.BytesIO, protocol: int) -> None:
        super().__init__(file, protocol)
        self.copied_storage_bytes = 0

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            # The default reduction pickles the tensor's storage, which the branch below copies.
            return obj.__reduce_ex__(pickle.HIGHEST_PROTOCOL)
        if isinstance(obj, torch.UntypedStorage | torch.TypedStorage):
            self.copied_storage_bytes += obj.nbytes()
            if self.copied_storage_bytes > _MAX_STORAGE_BYTES_COPIED_PER_WORKER:
                raise _StorageCopyLimitExceededError(f"{self.copied_storage_bytes:,} bytes of torch storage")
            return obj.__reduce__()
        return NotImplemented


def _return_dataset[T](dataset: T) -> T:
    return dataset


class _PickledOnceForWorkers(torch.utils.data.Dataset):
    """A map-style dataset whose spawned DataLoader workers all receive one pickle of `dataset`.

    Spawning pickles each worker's arguments separately, and a dataset spanning hundreds of repos takes
    seconds to pickle, so starting a host's workers one after another takes minutes. Workers are persistent
    and the dataset does not change while they spawn, so it is pickled once with `_ProcessIndependentPickler`
    and every worker unpickles those bytes directly into the underlying dataset, never into this wrapper. A
    dataset holding more torch storage than `_MAX_STORAGE_BYTES_COPIED_PER_WORKER` falls back to spawn's
    per-worker pickling, which shares its storages.
    """

    def __init__(self, dataset: Any) -> None:
        self._dataset = dataset
        self._pickled_dataset: bytes | None = None
        self._pickles_per_worker = False

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: Any) -> Any:
        return self._dataset[index]

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any]]:
        if self._pickled_dataset is None and not self._pickles_per_worker:
            buffer = io.BytesIO()
            pickler = _ProcessIndependentPickler(buffer, pickle.HIGHEST_PROTOCOL)
            try:
                pickler.dump(self._dataset)
            except _StorageCopyLimitExceededError as error:
                logging.info("Pickling the dataset once per DataLoader worker: it holds %s.", error)
                self._pickles_per_worker = True
            else:
                self._pickled_dataset = buffer.getvalue()
                logging.info(
                    "Pickled the dataset once (%.2f GB, %d bytes of copied torch storage) for every DataLoader worker.",
                    len(self._pickled_dataset) / 1e9,
                    pickler.copied_storage_bytes,
                )
        if self._pickles_per_worker:
            return _return_dataset, (self._dataset,)
        assert self._pickled_dataset is not None
        return pickle.loads, (self._pickled_dataset,)

    def release_pickled_dataset(self) -> None:
        """Free the cached pickle once every worker has spawned; a later spawn pickles the dataset again."""
        self._pickled_dataset = None


# The context `TorchDataLoader` spawns its workers with, also for scripts that run their own torch `DataLoader`.
WORKER_SPAWN_CONTEXT = _WorkerSpawnContext()


def _worker_init_fn(worker_id: int) -> None:
    """Configure Torch IPC/CPU limits and disable JAX GPU preallocation in a worker."""
    sharing_strategy = os.environ.get("OPTIMIST_DATALOADER_SHARING_STRATEGY")
    if sharing_strategy is not None:
        torch.multiprocessing.set_sharing_strategy(sharing_strategy)
    if sharing_strategy == "file_system":
        # Spawn makes the parent's resource-tracker descriptor inheritable in each worker. If
        # torch_shm_manager inherits it in turn, interpreter shutdown deadlocks: the parent waits
        # for the tracker while the tracker waits for EOF from the orphaned Torch manager.
        tracker_descriptor_is_inheritable = False
        os.set_inheritable(_multiprocessing_resource_tracker.getfd(), tracker_descriptor_is_inheritable)

    assigned_cpus = _assigned_worker_cpus(worker_id)
    if assigned_cpus is not None:
        os.sched_setaffinity(0, assigned_cpus)
        # Video decoding dominates a worker's time, and decoders otherwise run one FFmpeg thread each.
        lerobot_dataset_gcs_utils.set_video_decoder_threads(len(assigned_cpus))

    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class DataLoaderImpl(DataLoader):
    def __init__(
        self,
        data_config: _config_core.DataConfig,
        data_loader: TorchDataLoader,
        *,
        dataset_size: int | None = None,
    ):
        self._data_config = data_config
        self._data_loader = data_loader
        self._dataset_size = dataset_size

    def data_config(self) -> _config_core.DataConfig:
        return self._data_config

    @property
    def dataset_size(self) -> int | None:
        """Return the number of samples in the dataset, or None if unknown."""
        return self._data_loader.dataset_size if self._dataset_size is None else self._dataset_size

    def __iter__(self):
        yield from self._data_loader

    def acknowledge_consumed_batch(self) -> None:
        acknowledge = getattr(self._data_loader, "acknowledge_consumed_batch", None)
        if callable(acknowledge):
            acknowledge()

    def close(self) -> None:
        self._data_loader.close()
