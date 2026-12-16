"""PyTorch DataLoader adapters for rolling-fragment transition leases."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextlib import nullcontext
import dataclasses
import pathlib
from typing import Any, Protocol

import numpy as np
import torch.utils.data

import optimist_core.array_typing as at
from optimist_data import dataset_shard_plan
from optimist_data import joint_lerobot_dataset
from optimist_data import lerobot_asset_provider
from optimist_data import lerobot_rl_dataset
from optimist_data.rolling_fragments import cache as rolling_fragment_cache


class FragmentLeaseSource(Protocol):
    """Issue transitions and release their leases after a batch is consumed."""

    def issue(self) -> rolling_fragment_cache.IssuedTransition: ...

    def acknowledge(self, lease_ids: tuple[str, ...]) -> None: ...


@dataclasses.dataclass(frozen=True)
class RollingFragmentSamplingSpec:
    """Inputs for one rolling-fragment plan on a stable LeRobot dataset."""

    lease_source: FragmentLeaseSource
    num_samples: int
    fragment_cache_root: str
    eligible_start_frames_by_source: Mapping[dataset_shard_plan.DatasetSourceId, tuple[int, ...]]
    dataset_cache_key: str | None = None

    def __post_init__(self) -> None:
        if self.num_samples <= 0:
            raise ValueError("Rolling fragment sampling requires num_samples > 0.")
        if self.dataset_cache_key is not None and (
            len(self.dataset_cache_key) != 64
            or any(character not in "0123456789abcdef" for character in self.dataset_cache_key)
        ):
            raise ValueError("dataset_cache_key must be a lowercase SHA-256 digest when set.")


@dataclasses.dataclass(frozen=True)
class ActiveTransition:
    """Transition whose assets are routed through a ready fragment."""

    cache_root: pathlib.Path
    fragment_id: str
    start_frame: int


@dataclasses.dataclass(frozen=True)
class _ReadyFragmentAssetProvider:
    transition: ActiveTransition

    @property
    def fragment_path(self) -> pathlib.Path:
        transition = self.transition
        return transition.cache_root / "fragments" / "ready" / transition.fragment_id

    def resolve_path(self, source_path: str) -> str:
        parsed = _parse_gcs_path(source_path)
        if parsed is None:
            return source_path
        bucket, object_name = parsed
        bucket_path = pathlib.PurePosixPath(bucket)
        if bucket_path.is_absolute() or len(bucket_path.parts) != 1 or bucket_path == pathlib.PurePosixPath("."):
            raise ValueError(f"Unsafe GCS bucket name in {source_path!r}.")
        local_path = self.fragment_path.joinpath("payloads", bucket, *object_name.parts)
        if not local_path.exists():
            raise FileNotFoundError(
                f"Active fragment {self.transition.fragment_id!r} is missing payload {source_path!r}: {local_path}."
            )
        return str(local_path)


@contextmanager
def activate(cache_root: pathlib.Path, fragment_id: str, start_frame: int) -> Iterator[None]:
    """Route reads in this context through one ready fragment and transition."""
    provider = _ReadyFragmentAssetProvider(ActiveTransition(cache_root, fragment_id, start_frame))
    with lerobot_asset_provider.activate(provider):
        yield


def active_transition() -> ActiveTransition | None:
    provider = lerobot_asset_provider.active_provider()
    return provider.transition if isinstance(provider, _ReadyFragmentAssetProvider) else None


def _parse_gcs_path(path: str) -> tuple[str, pathlib.PurePosixPath] | None:
    if path.startswith("gs://"):
        bucket_and_object = path.removeprefix("gs://").split("/", maxsplit=1)
    elif path.startswith("/gcs/"):
        bucket_and_object = path.removeprefix("/gcs/").split("/", maxsplit=1)
    else:
        return None
    if len(bucket_and_object) != 2:
        return None
    object_name = pathlib.PurePosixPath(bucket_and_object[1])
    if object_name.is_absolute() or ".." in object_name.parts:
        raise ValueError(f"Unsafe GCS object path {path!r}.")
    return bucket_and_object[0], object_name


@dataclasses.dataclass(frozen=True)
class LeasedDatasetIndex:
    """Resolved dataset index paired with the fragment lease that makes it readable."""

    dataset_index: int
    lease_id: str
    fragment_id: str
    start_frame: int


@dataclasses.dataclass(frozen=True)
class _LeafIndex:
    repo_id: str
    global_offset: int
    sample_positions: at.Int[np.ndarray, " sampleable_frames"]
    frame_indices: at.Int[np.ndarray, " sampleable_frames"]


DatasetTree = lerobot_rl_dataset.BaseLeRobotRlDataset | joint_lerobot_dataset.JointLeRobotDataset


def _iter_dataset_leaves(
    dataset: DatasetTree,
    active_children: dict[tuple[int, ...], set[int]] | None,
    source_prefix: tuple[int, ...] = (),
    dataset_offset: int = 0,
) -> Iterator[tuple[tuple[int, ...], int, lerobot_rl_dataset.BaseLeRobotRlDataset]]:
    if isinstance(dataset, joint_lerobot_dataset.JointLeRobotDataset):
        sub_dataset_offset = dataset_offset
        indices = (
            range(len(dataset.datasets)) if active_children is None else sorted(active_children.get(source_prefix, ()))
        )
        if len(indices) != len(dataset.datasets):
            raise ValueError(
                f"Joint dataset {source_prefix} retained {len(dataset.datasets)} children, "
                f"but the host plan has active children {indices}."
            )
        for sub_index, sub_dataset in zip(indices, dataset.datasets, strict=True):
            yield from _iter_dataset_leaves(
                sub_dataset, active_children, (*source_prefix, sub_index), sub_dataset_offset
            )
            sub_dataset_offset += len(sub_dataset)
        return
    if not isinstance(dataset, lerobot_rl_dataset.BaseLeRobotRlDataset):
        raise TypeError(f"Unsupported rolling-fragment dataset type {type(dataset).__name__}.")
    yield source_prefix, dataset_offset, dataset


class TransitionIndex:
    """Map catalog transition keys to indices in a possibly nested concatenated dataset.

    Each source ID is the path through joint-dataset children followed by the leaf dataset-spec index.
    """

    def __init__(
        self,
        dataset: DatasetTree,
        *,
        eligible_start_frames_by_source: Mapping[dataset_shard_plan.DatasetSourceId, tuple[int, ...]] | None = None,
    ):
        # JointLeRobotDataset drops empty children, preserving order. Recover their original indices
        # from the host plan even on a dataset cache hit. Spec indices within a leaf never compact.
        active_children = None
        if eligible_start_frames_by_source is not None:
            active_children = {}
            for source_id, starts in eligible_start_frames_by_source.items():
                if not source_id or any(index < 0 for index in source_id):
                    raise ValueError(f"Invalid rolling fragment source ID {source_id}.")
                for depth, child in enumerate(source_id[:-1]):
                    prefix = source_id[:depth]
                    if (*prefix, child) in eligible_start_frames_by_source:
                        raise ValueError(f"Source {source_id} is nested below a dataset spec.")
                    if starts:
                        active_children.setdefault(prefix, set()).add(child)

        self._leaves: dict[tuple[int, ...], _LeafIndex] = {}
        for source_prefix, dataset_offset, leaf_dataset in _iter_dataset_leaves(dataset, active_children):
            global_index = leaf_dataset.global_index
            for dataset_index, spec in enumerate(leaf_dataset.dataset_specs):
                sample_positions = np.flatnonzero(global_index[:, 0] == dataset_index)
                frame_indices = global_index[sample_positions, 1]
                source_id = (*source_prefix, dataset_index)
                if frame_indices.size and np.any(frame_indices[1:] <= frame_indices[:-1]):
                    raise ValueError(f"Source {source_id} global frame index is not strictly increasing.")
                if eligible_start_frames_by_source is not None and not np.array_equal(
                    frame_indices, eligible_start_frames_by_source.get(source_id)
                ):
                    raise ValueError(f"Source {source_id} dataset frames disagree with the host plan.")
                self._leaves[source_id] = _LeafIndex(
                    repo_id=spec.repo_id,
                    global_offset=dataset_offset,
                    sample_positions=sample_positions,
                    frame_indices=frame_indices,
                )

        if eligible_start_frames_by_source is not None:
            for source_id, starts in eligible_start_frames_by_source.items():
                if starts and source_id not in self._leaves:
                    raise ValueError(f"No dataset leaf for active source {source_id}.")

    def resolve(self, source_id: tuple[int, ...], frame_index: int, *, repo_id: str | None = None) -> int:
        leaf = self._leaves.get(source_id)
        if leaf is None:
            raise KeyError(f"No dataset leaf for fragment source {source_id}.")
        if repo_id is not None and repo_id != leaf.repo_id:
            raise ValueError(f"Source {source_id} belongs to {leaf.repo_id!r}, but its lease names {repo_id!r}.")
        position = int(np.searchsorted(leaf.frame_indices, frame_index))
        if position >= len(leaf.frame_indices) or int(leaf.frame_indices[position]) != frame_index:
            raise KeyError(f"Frame {frame_index} is not sampleable in source {source_id}.")
        return leaf.global_offset + int(leaf.sample_positions[position])


class LeasedDataset(torch.utils.data.Dataset):
    """Load samples under their active fragment context and attach lease metadata.

    A ``LeasedDatasetIndex`` activates its fragment while the wrapped dataset loads the sample, then adds the
    reserved ``_fragment_id`` and ``_fragment_lease_id`` keys consumed by the training loader.
    """

    def __init__(self, dataset: torch.utils.data.Dataset, *, fragment_cache_root: str | None = None) -> None:
        self._dataset = dataset
        self._fragment_cache_root = None if fragment_cache_root is None else pathlib.Path(fragment_cache_root)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: LeasedDatasetIndex | int) -> Any:
        if isinstance(index, LeasedDatasetIndex):
            fragment_context = (
                nullcontext()
                if self._fragment_cache_root is None
                else activate(self._fragment_cache_root, index.fragment_id, index.start_frame)
            )
            try:
                with fragment_context:
                    sample = self._dataset[index.dataset_index]
            except Exception as error:
                # A DataLoader worker reports only the traceback, which does not say which transition failed.
                error.add_note(f"While loading transition start {index.start_frame} of fragment {index.fragment_id}.")
                raise
            if not isinstance(sample, dict):
                raise TypeError("Rolling-fragment training samples must be dictionaries.")
            return {
                **sample,
                "_fragment_id": index.fragment_id,
                "_fragment_lease_id": index.lease_id,
            }
        return self._dataset[index]


class FragmentSampler(torch.utils.data.Sampler[LeasedDatasetIndex]):
    """Translate uniform ready-pool samples into dataset indices."""

    def __init__(
        self,
        lease_source: FragmentLeaseSource,
        transition_index: TransitionIndex,
        *,
        num_samples: int,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        self._lease_source = lease_source
        self._transition_index = transition_index
        self._num_samples = num_samples

    def __len__(self) -> int:
        return self._num_samples

    def __iter__(self) -> Iterator[LeasedDatasetIndex]:
        for _ in range(self._num_samples):
            issued_transition = self._lease_source.issue()
            yield LeasedDatasetIndex(
                dataset_index=self._transition_index.resolve(
                    issued_transition.source_id,
                    issued_transition.start_frame,
                    repo_id=issued_transition.repo_id,
                ),
                lease_id=issued_transition.lease_id,
                fragment_id=issued_transition.fragment_id,
                start_frame=issued_transition.start_frame,
            )

    def acknowledge(self, lease_ids: tuple[str, ...]) -> None:
        self._lease_source.acknowledge(lease_ids)
