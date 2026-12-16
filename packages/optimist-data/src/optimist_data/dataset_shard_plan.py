"""Shared normalized dataset-inventory types for rolling-fragment planning."""

from collections.abc import Iterable
import dataclasses

from optimist_core import gcs_download

# Index path of a dataset occurrence in the resolved data config. Flat configs use
# `(spec_index,)`; joint configs use `(sub_config_index, spec_index)`. The loader follows
# the same path while recursively constructing constituent datasets.
type DatasetSourceId = tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class OwnershipGroup:
    """Retained positional episodes grouped by their packed-file ownership.

    ``assignment_index`` is the stable ordering key for the source's retained episode
    groups. Inventory producers emit unique nonnegative indices and disjoint, nonempty
    episode sets.
    """

    assignment_index: int
    episode_positions: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class EpisodeRoutedObject:
    """One payload object and every positional episode that may require it.

    The positions may include filtered-out episodes. The planner includes the object
    reference needed by transitions at one or more retained positions in this tuple.
    """

    object_ref: gcs_download.GcsObjectRef
    required_episode_positions: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class DatasetShardInventory:
    """Normalized objects and ownership inputs for one configured dataset occurrence.

    Ownership groups cover exactly the retained positional episodes. Resident objects are
    available to every transition; episode objects are routed by their required positions.
    ``num_episodes`` is the complete episode count from the source metadata.
    ``source_fingerprint`` binds eligibility sidecars to exact metadata, data, and latent object
    generations.
    """

    source_id: DatasetSourceId
    repo_id: str
    num_episodes: int
    ownership_groups: tuple[OwnershipGroup, ...]
    resident_objects: tuple[gcs_download.GcsObjectRef, ...]
    episode_objects: tuple[EpisodeRoutedObject, ...]
    source_fingerprint: str


def deduplicate_objects(
    objects: Iterable[gcs_download.GcsObjectRef],
) -> tuple[gcs_download.GcsObjectRef, ...]:
    """Return one immutable reference per object name, ordered by object name.

    Object names become relative paths within the materialized cache, so differing
    references may not share a name.
    """
    by_object_name: dict[str, gcs_download.GcsObjectRef] = {}
    for object_ref in objects:
        previous = by_object_name.get(object_ref.object_name)
        if previous is not None and previous != object_ref:
            raise ValueError(
                f"Conflicting GCS references share object name {object_ref.object_name!r} and map to the same "
                f"cache path: {previous!r} and {object_ref!r}."
            )
        by_object_name[object_ref.object_name] = object_ref
    return tuple(sorted(by_object_name.values(), key=lambda object_ref: object_ref.object_name))
