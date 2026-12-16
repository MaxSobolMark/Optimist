"""Shared transformations of data-config factories."""

import dataclasses
from typing import Literal

from optimist.training.config.train_config import TrainConfig
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.lerobot_base import DiscoverableLeRobotDataConfig


def with_discover_split(
    data_factory: DataConfigFactory,
    split: Literal["train", "val", "all"],
) -> DataConfigFactory:
    """Set ``discover_split`` on every LeRobot leaf that declares that dataclass field.

    Factories without discovery semantics are returned unchanged.
    """
    if isinstance(data_factory, JointLeRobotDataConfig):
        sub_datasets = tuple(
            dataclasses.replace(
                sub_dataset,
                factory=with_discover_split(sub_dataset.factory, split),
            )
            for sub_dataset in data_factory.sub_datasets
        )
        return dataclasses.replace(data_factory, sub_datasets=sub_datasets)
    if "discover_split" in {field.name for field in dataclasses.fields(data_factory)}:
        return dataclasses.replace(data_factory, discover_split=split)
    return data_factory


def select_lerobot_dataset_factory(
    data_factory: DataConfigFactory,
    dataset_kind: str,
) -> DiscoverableLeRobotDataConfig:
    """Select one LeRobot source factory from a standalone or joint data factory."""
    if isinstance(data_factory, JointLeRobotDataConfig):
        candidates = tuple(
            sub_dataset.factory
            for sub_dataset in data_factory.sub_datasets
            if isinstance(sub_dataset.factory, DiscoverableLeRobotDataConfig)
        )
    elif isinstance(data_factory, DiscoverableLeRobotDataConfig):
        candidates = (data_factory,)
    else:
        candidates = ()

    matches = tuple(factory for factory in candidates if factory.dataset_kind == dataset_kind)
    if len(matches) == 1:
        return matches[0]

    available_kinds = sorted(factory.dataset_kind for factory in candidates)
    if not matches:
        raise ValueError(
            f"Data factory {type(data_factory).__name__} has no {dataset_kind!r} LeRobot source; "
            f"available kinds: {available_kinds}."
        )
    raise ValueError(
        f"Data factory {type(data_factory).__name__} has {len(matches)} {dataset_kind!r} LeRobot sources; "
        "dataset kinds must be unique within a joint config."
    )


def narrow_lerobot_dataset_factory(
    data_factory: DataConfigFactory,
    replacement: DiscoverableLeRobotDataConfig,
) -> DataConfigFactory:
    """Replace a standalone source or retain only its matching joint sub-dataset.

    Narrowing a joint factory preserves the selected sub-dataset's weight, start stride, and store
    overrides while replacing its source factory.
    """
    selected = select_lerobot_dataset_factory(data_factory, replacement.dataset_kind)
    if not isinstance(data_factory, JointLeRobotDataConfig):
        return replacement

    selected_sub_dataset = next(
        sub_dataset for sub_dataset in data_factory.sub_datasets if sub_dataset.factory is selected
    )
    return dataclasses.replace(
        data_factory,
        sub_datasets=(dataclasses.replace(selected_sub_dataset, factory=replacement),),
    )


def with_validation_embeddings(data: JointLeRobotDataConfig, embeddings_dir: str) -> JointLeRobotDataConfig:
    """Read one precomputed prompt store instead of packing tokens for a latent producer."""
    if not embeddings_dir.strip():
        raise ValueError("Validation requires a non-empty text embeddings directory.")
    if data.resolved_datasets_path is not None:
        raise ValueError(
            "Changing the prompt store invalidates the pinned dataset manifest. "
            "Use a validation recipe with independent discovery or rebuild its manifest."
        )
    if not all(hasattr(sub.factory, "text_embeddings_dir") for sub in data.sub_datasets):
        raise ValueError("Every joint validation source must support text_embeddings_dir.")
    return dataclasses.replace(
        data,
        online_text_encoder=None,
        sub_datasets=tuple(
            dataclasses.replace(sub, factory=dataclasses.replace(sub.factory, text_embeddings_dir=embeddings_dir))
            for sub in data.sub_datasets
        ),
    )


def plot_validation_data_factory(train_config: TrainConfig) -> DataConfigFactory:
    """Preserve the chosen evaluation split and decode only the views needed for validation."""
    data_factory = train_config.data
    # Value-only validation reads only observation_video, never the (large) prediction_video target: dropping its decode
    # avoids exhausting host RAM on long trajectories. `dataset_t0` conditioning reads the prediction video's first
    # frame, so it keeps the view.
    if (
        train_config.validation_mode == "value_only"
        and getattr(train_config.model, "expert_video_conditioning", "none") != "dataset_t0"
    ):
        if "drop_prediction_video_views" not in {field.name for field in dataclasses.fields(data_factory)}:
            raise ValueError(
                "Value-only validation drops the prediction video views to avoid decoding the full prediction video, "
                f"but {type(data_factory).__name__} has no drop_prediction_video_views field. Add the field to the "
                "factory, or set validation_mode to 'value_and_video'."
            )
        data_factory = dataclasses.replace(data_factory, drop_prediction_video_views=True)
    return data_factory
