"""Content-addressed rolling fragment cache and uniform ready-pool sampler."""

import collections
from collections.abc import Mapping
import concurrent.futures
import contextlib
import dataclasses
import errno
import functools
import logging
import os
import pathlib
import shutil
import threading
import time
from typing import Protocol
import uuid

import numpy as np
import psutil

from optimist_data.rolling_fragments import plan as rolling_fragment_plan

_SAMPLER_STATE_VERSION = 1
# The version of the exact-resume snapshot that a sampler built with `replay_prefetched` writes and reads: it also lists
# the transitions drawn but not yet consumed, so a resume replays them.
_EXACT_RESUME_SAMPLER_STATE_VERSION = 2
_ALLOCATED_BYTES_SCAN_INTERVAL_SECONDS = 10.0
# The refill loop activates fragments one at a time, in stream order. Most of a fragment's staging time is
# fetching its payloads, so those of the next fragments are fetched on these threads while the loop works.
_PRESTAGE_THREADS = 8
_PRESTAGE_FRAGMENTS_AHEAD = 16
# PyTorch's `file_system` sharing strategy backs every tensor a DataLoader worker sends with a POSIX
# shared-memory object named `/torch_<pid>_<random>_<counter>`, which Linux exposes under /dev/shm.
_SHARED_MEMORY_DIRECTORY = pathlib.Path("/dev/shm")
_DATALOADER_SHARED_MEMORY_PREFIX = "torch_"


def _filesystem_is_ram_backed(path: pathlib.Path, mounts_path: pathlib.Path = pathlib.Path("/proc/mounts")) -> bool:
    """Return whether `path` lives on a tmpfs, whose files consume RAM rather than disk.

    `path` belongs to the longest mount point containing it. Without a mount table (not Linux), returns False.
    """
    if not mounts_path.exists():
        return False
    resolved_path = os.path.realpath(path)
    containing_mount_point, containing_filesystem_type = "", ""
    for line in mounts_path.read_text().splitlines():
        _, escaped_mount_point, filesystem_type, *_ = line.split()
        # The mount table escapes spaces in mount points as octal `\040`.
        mount_point = escaped_mount_point.replace("\\040", " ")
        contains_path = resolved_path == mount_point or resolved_path.startswith(mount_point.rstrip("/") + "/")
        if contains_path and len(mount_point) > len(containing_mount_point):
            containing_mount_point, containing_filesystem_type = mount_point, filesystem_type
    return containing_filesystem_type == "tmpfs"


@dataclasses.dataclass(frozen=True)
class CacheThresholds:
    """Ready-pool thresholds expressed in transitions and bytes."""

    low_transitions: int
    target_transitions: int
    high_bytes: int
    emergency_transitions: int
    mandatory_free_bytes: int
    concurrent_allocation_reserve_bytes: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.emergency_transitions <= self.low_transitions <= self.target_transitions:
            raise ValueError("Thresholds require 0 <= emergency_transitions <= low_transitions <= target_transitions.")
        if self.high_bytes <= 0 or self.mandatory_free_bytes < 0 or self.concurrent_allocation_reserve_bytes < 0:
            raise ValueError(
                "high_bytes must be positive, and mandatory_free_bytes and "
                "concurrent_allocation_reserve_bytes must be non-negative."
            )


@dataclasses.dataclass(frozen=True)
class IssuedTransition:
    """One sampler lease retained until its returned batch is consumed."""

    lease_id: str
    fragment_id: str
    source_id: tuple[int, ...]
    repo_id: str
    episode_position: int
    start_frame: int


@dataclasses.dataclass(frozen=True)
class ReadyPoolMetrics:
    """Sampler occupancy and cache-footprint measurements.

    ``ready_fragments`` includes fragments retained only by outstanding leases, while
    ``ready_transitions`` counts only unleased transitions available for sampling.
    The sampler reports an estimated ``ready_bytes`` value from catalog metadata. The runtime replaces
    that estimate with allocated blocks across the process cache before applying disk thresholds.
    """

    ready_fragments: int
    ready_transitions: int
    ready_bytes: int
    outstanding_leases: int
    stream_fragments_remaining: int
    window_rolls: int = 0


class FragmentArtifactStore(Protocol):
    """Resident fragment artifacts managed by the rolling-cache runtime."""

    def materialize(self, fragment_id: str) -> None: ...

    def prestage(self, fragment_id: str) -> None:
        """Fetch ahead the shared payloads that `materialize(fragment_id)` would otherwise download itself.

        Must be safe to call concurrently for different fragments.
        """

    def is_staged(self, fragment_id: str) -> bool:
        """Whether the fragment's staged artifacts are all in place."""
        ...

    def estimated_staging_bytes(self, fragment_id: str) -> int:
        """Upper bound on the cache bytes `materialize(fragment_id)` allocates."""
        ...

    def reserve_fragment_staging(self, required_bytes: int) -> tuple[str, ...]: ...

    def collect_unreferenced_payloads(self) -> tuple[str, ...]: ...

    def evict(self, fragment_id: str) -> None: ...


class FragmentCacheLayout:
    """Filesystem layout and cleanup operations for one process's rolling cache.

    `dataloader_reserve_bytes` is the part of the required free space
    (`CacheThresholds.concurrent_allocation_reserve_bytes`) that refill and staging hold for DataLoader
    batches in shared memory; `free_bytes` credits batches already there against it.
    """

    def __init__(
        self,
        root: str,
        *,
        dataloader_reserve_bytes: int = 0,
        shared_memory_directory: pathlib.Path = _SHARED_MEMORY_DIRECTORY,
    ) -> None:
        if dataloader_reserve_bytes < 0:
            raise ValueError(f"dataloader_reserve_bytes must be non-negative, got {dataloader_reserve_bytes}.")
        self.root = pathlib.Path(os.path.expanduser(root))
        self.resident = self.root / "resident"
        self.incoming = self.root / "fragments" / "incoming"
        self.ready = self.root / "fragments" / "ready"
        self.video_cache = self.root / "video_cache"
        self.cache_state = self.root / "cache_state"
        self._dataloader_reserve_bytes = dataloader_reserve_bytes
        self._shared_memory_directory = shared_memory_directory

    def initialize(self) -> None:
        for directory in (self.resident, self.incoming, self.ready, self.video_cache, self.cache_state):
            directory.mkdir(parents=True, exist_ok=True)
        for partial in self.incoming.iterdir():
            if partial.name.endswith(".partial") or ".partial." in partial.name:
                if partial.is_dir():
                    shutil.rmtree(partial)
                else:
                    partial.unlink()

    def ready_path(self, fragment_id: str) -> pathlib.Path:
        if not fragment_id or "/" in fragment_id or fragment_id in {".", ".."}:
            raise ValueError(f"Invalid fragment ID {fragment_id!r}.")
        return self.ready / fragment_id

    def fragment_is_ready(self, fragment_id: str) -> bool:
        path = self.ready_path(fragment_id)
        return path.is_dir() and (path / "manifest.json").is_file()

    def evict(self, fragment_id: str) -> None:
        path = self.ready_path(fragment_id)
        if path.exists():
            shutil.rmtree(path)

    def free_bytes(self) -> int:
        """Return the space the cache may count as free on its filesystem.

        On a tmpfs the cache competes with every process for RAM, so free space is also bounded by the
        kernel's `MemAvailable`; otherwise loader workers whose memory grows could exhaust the host while
        the tmpfs still reports room. PyTorch shared-memory objects already in `shared_memory_directory`,
        when it shares this filesystem, occupy space `dataloader_reserve_bytes` sets aside for DataLoader
        batches, so up to that many bytes of them count as free rather than being charged against the
        reserve a second time. Batches shared through PyTorch's `file_descriptor` strategy are unlinked,
        so they earn no credit and the full reserve stays enforced.
        """
        stats = os.statvfs(self.root)
        free_bytes = stats.f_bavail * stats.f_frsize
        if self._root_is_ram_backed:
            # On Linux, psutil reports the kernel's `MemAvailable` estimate.
            free_bytes = min(free_bytes, psutil.virtual_memory().available)
        return free_bytes + min(self._dataloader_reserve_bytes, self._dataloader_shared_memory_bytes())

    @functools.cached_property
    def _root_is_ram_backed(self) -> bool:
        return _filesystem_is_ram_backed(self.root)

    def _dataloader_shared_memory_bytes(self) -> int:
        """Return the allocated bytes of PyTorch `file_system` shared-memory objects (`torch_*`), from any process.

        Scans `shared_memory_directory`; returns 0 when the reserve is zero or that directory is on a
        different filesystem from the cache root.
        """
        if self._dataloader_reserve_bytes == 0 or not self._shared_memory_directory.is_dir():
            return 0
        if self._shared_memory_directory.stat().st_dev != self.root.stat().st_dev:
            return 0
        held_bytes = 0
        with os.scandir(self._shared_memory_directory) as entries:
            for entry in entries:
                if entry.name.startswith(_DATALOADER_SHARED_MEMORY_PREFIX):
                    with contextlib.suppress(FileNotFoundError):
                        held_bytes += entry.stat(follow_symlinks=False).st_blocks * 512
        return held_bytes

    def allocated_bytes(self) -> int:
        """Return blocks allocated anywhere beneath this process's cache root."""
        allocated = 0
        with contextlib.suppress(FileNotFoundError):
            allocated += self.root.lstat().st_blocks * 512
        for directory, directory_names, file_names in os.walk(self.root):
            for name in (*directory_names, *file_names):
                with contextlib.suppress(FileNotFoundError):
                    allocated += (pathlib.Path(directory) / name).lstat().st_blocks * 512
        return allocated


class _PrefixSumTree:
    """Fixed-capacity Fenwick tree over non-negative integer weights, for proportional draws in O(log n)."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._tree = [0] * (capacity + 1)
        self._total = 0

    @property
    def total(self) -> int:
        return self._total

    def add(self, position: int, delta: int) -> None:
        """Add `delta` to the weight at 0-based `position`; the weight must stay non-negative."""
        if not 0 <= position < self._capacity:
            raise IndexError(f"Position {position} is outside the tree's capacity {self._capacity}.")
        index = position + 1
        while index < len(self._tree):
            self._tree[index] += delta
            index += index & -index
        self._total += delta

    def first_position_exceeding(self, draw: int) -> int:
        """The first position whose inclusive prefix sum exceeds `draw`, for `0 <= draw < total`.

        That position always has positive weight.
        """
        if not 0 <= draw < self._total:
            raise ValueError(f"Draw {draw} is outside [0, {self._total}).")
        position = 0
        step = 1 << self._capacity.bit_length()
        while step:
            candidate = position + step
            if candidate < len(self._tree) and self._tree[candidate] <= draw:
                position = candidate
                draw -= self._tree[candidate]
            step >>= 1
        return position


class ReadyPoolSampler:
    """Uniform sampler over ready, unconsumed transitions with explicit leases.

    A fragment is selected proportional to its remaining transition count and then
    one of its remaining transitions is selected uniformly. Therefore every ready
    transition has identical probability at each draw.
    """

    def __init__(
        self,
        catalog: rolling_fragment_plan.FragmentCatalog,
        host_plan: rolling_fragment_plan.HostFragmentPlan,
        *,
        seed: int,
        replay_prefetched: bool = False,
    ) -> None:
        self._replay_prefetched = replay_prefetched
        self._replay: collections.deque[tuple[str, int]] = collections.deque()
        self._catalog_id = catalog.catalog_id
        self._fragments = rolling_fragment_plan.fragment_by_id(catalog)
        unknown = set(host_plan.fragment_ids) - self._fragments.keys()
        if unknown:
            raise ValueError(f"Host plan contains fragments absent from catalog: {sorted(unknown)[:10]}.")
        if len(host_plan.fragment_ids) != len(set(host_plan.fragment_ids)):
            raise ValueError("Host plan repeats fragment IDs.")
        self._stream = host_plan.fragment_ids
        self._stream_cursor = 0
        self._remaining_by_fragment: dict[str, list[int]] = {}
        # Draw index over `_remaining_by_fragment`, which only grows within an epoch:
        # `_fragment_ids_by_position[i]` is the map's i-th key and position i of `_remaining_counts` holds
        # its remaining count. Positions follow the map's insertion order, so a draw selects the same
        # fragment a cumulative sum over the map would. `_position_by_fragment_id` is the inverse of
        # `_fragment_ids_by_position`. `_fragments_with_remaining` holds exactly the fragments with a nonzero
        # count.
        self._fragment_ids_by_position: list[str] = []
        self._position_by_fragment_id: dict[str, int] = {}
        self._remaining_counts = _PrefixSumTree(len(self._stream))
        self._fragments_with_remaining: set[str] = set()
        self._outstanding: dict[str, tuple[str, int]] = {}
        # Survivor set of the most recently committed checkpoint. Retirement may not outrun it, so a
        # resume from that checkpoint always finds the data it requeues still on disk.
        self._frontier: dict[str, frozenset[int]] = {}
        # Survivor sets of checkpoints snapshotted but not yet committed, by step. They pin data like the
        # frontier does, since a pending checkpoint becomes the frontier once it is durable.
        self._pending_pins: dict[int, dict[str, frozenset[int]]] = {}
        self._window_rolls = 0
        self._initial_window_filled = False
        self._refill_active = True
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def next_stream_fragment_id(self) -> str | None:
        with self._lock:
            if self._stream_cursor >= len(self._stream):
                return None
            return self._stream[self._stream_cursor]

    def upcoming_stream_fragment_ids(self, count: int) -> tuple[str, ...]:
        """The next `count` fragments of the stream that are not yet active, the next one first."""
        with self._lock:
            return tuple(self._stream[self._stream_cursor : self._stream_cursor + count])

    def planned_fragment_ids(self) -> frozenset[str]:
        return frozenset(self._stream)

    def mark_next_fragment_ready(self, fragment_id: str) -> None:
        """Activate the next planned fragment after its files are verified."""
        with self._lock:
            if self._stream_cursor >= len(self._stream):
                raise RuntimeError("All planned fragments are already active or consumed.")
            expected = self._stream[self._stream_cursor]
            if fragment_id != expected:
                raise ValueError(f"Ready fragment {fragment_id} is out of stream order; expected {expected}.")
            self._activate(fragment_id, list(range(self._fragments[fragment_id].num_transitions)))
            self._stream_cursor += 1

    def _activate(self, fragment_id: str, remaining: list[int]) -> None:
        """Add a not-yet-active fragment with its remaining transition indices to the map and draw index."""
        position = len(self._fragment_ids_by_position)
        self._remaining_by_fragment[fragment_id] = remaining
        self._fragment_ids_by_position.append(fragment_id)
        self._position_by_fragment_id[fragment_id] = position
        if remaining:
            self._remaining_counts.add(position, len(remaining))
            self._fragments_with_remaining.add(fragment_id)

    def _note_transition_taken(self, fragment_id: str) -> None:
        """Keep the draw index in step after one transition left `fragment_id`'s remaining list."""
        self._remaining_counts.add(self._position_by_fragment_id[fragment_id], -1)
        if not self._remaining_by_fragment[fragment_id]:
            self._fragments_with_remaining.discard(fragment_id)

    def sample(self) -> IssuedTransition:
        with self._lock:
            if self._replay:
                fragment_id, transition_index = self._replay.popleft()
                # `remove` keeps the other entries in order, so draws after the replay see the lists the
                # original run had.
                self._remaining_by_fragment[fragment_id].remove(transition_index)
                self._note_transition_taken(fragment_id)
            else:
                total = self._remaining_counts.total
                if total == 0:
                    raise RuntimeError("No ready transitions are available.")
                draw = int(self._rng.integers(total))
                position = self._remaining_counts.first_position_exceeding(draw)
                fragment_id = self._fragment_ids_by_position[position]
                remaining = self._remaining_by_fragment[fragment_id]
                transition_offset = int(self._rng.integers(len(remaining)))
                transition_index = remaining[transition_offset]
                remaining[transition_offset] = remaining[-1]
                remaining.pop()
                self._note_transition_taken(fragment_id)
            lease_id = uuid.uuid4().hex
            self._outstanding[lease_id] = (fragment_id, transition_index)
            fragment = self._fragments[fragment_id]
            return IssuedTransition(
                lease_id=lease_id,
                fragment_id=fragment_id,
                source_id=fragment.source_id,
                repo_id=fragment.repo_id,
                episode_position=fragment.episode_position,
                start_frame=fragment.start_frames[transition_index],
            )

    def acknowledge(self, lease_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Release leases and return fragment IDs whose staged data can now be deleted entirely."""
        deletable, _ = self.acknowledge_partitioned(lease_ids)
        return deletable

    def acknowledge_partitioned(self, lease_ids: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Release leases, partitioning the touched fragments into deletable and still-referenced sets.

        Acknowledgement is the point at which a transition stops being required. Fragments nothing
        references any more are returned only in the first tuple; the second tuple contains touched
        fragments that remain referenced.
        """
        with self._lock:
            unknown = [lease_id for lease_id in lease_ids if lease_id not in self._outstanding]
            if unknown:
                raise KeyError(f"Cannot acknowledge unknown leases: {unknown[:10]}.")
            touched = set()
            for lease_id in lease_ids:
                fragment_id, _ = self._outstanding.pop(lease_id)
                touched.add(fragment_id)
            return self._partition_deletable_and_referenced(touched)

    def _partition_deletable_and_referenced(self, fragment_ids: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split active fragments into those nothing references and those still referenced."""
        outstanding_fragment_ids = {fragment_id for fragment_id, _ in self._outstanding.values()}
        deletable = {
            fragment_id
            for fragment_id in fragment_ids
            if not self._remaining_by_fragment[fragment_id]
            and fragment_id not in outstanding_fragment_ids
            and not self._frontier.get(fragment_id)
            and not any(pin.get(fragment_id) for pin in self._pending_pins.values())
        }
        return tuple(sorted(deletable)), tuple(sorted(fragment_ids - deletable))

    def _survivors_by_fragment(self) -> dict[str, frozenset[int]]:
        survivors: dict[str, set[int]] = {
            fragment_id: set(self._remaining_by_fragment[fragment_id]) for fragment_id in self._fragments_with_remaining
        }
        for fragment_id, transition_index in self._outstanding.values():
            survivors.setdefault(fragment_id, set()).add(transition_index)
        return {fragment_id: frozenset(indices) for fragment_id, indices in survivors.items()}

    def advance_frontier(self, checkpoint_step: int | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Move the frontier, the oldest state retirement must keep recoverable, to a durable checkpoint.

        Called once a checkpoint is durable. Until then the previous frontier holds, so data a resume
        would requeue is never deallocated ahead of the checkpoint that still references it.
        `checkpoint_step` names the checkpoint whose `snapshot(checkpoint_step=...)` pin becomes the frontier.
        Without it the frontier is the live survivor set, which is the right one for a sampler just restored
        from a checkpoint. Returns the fragments the old and new frontiers pin, partitioned like
        `acknowledge_partitioned`.
        """
        with self._lock:
            previous_frontier_ids = set(self._frontier)
            if checkpoint_step is None:
                self._frontier = self._survivors_by_fragment()
            else:
                self._frontier = self._pop_pending_pin(checkpoint_step)
            return self._partition_deletable_and_referenced(previous_frontier_ids | set(self._frontier))

    def release_pending_pin(self, checkpoint_step: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Drop the pending pin of a checkpoint that will not be committed.

        Returns the pinned fragments partitioned like `acknowledge_partitioned`, so data that only this pin kept
        can be retired.
        """
        with self._lock:
            return self._partition_deletable_and_referenced(set(self._pop_pending_pin(checkpoint_step)))

    def _pop_pending_pin(self, checkpoint_step: int) -> dict[str, frozenset[int]]:
        pin = self._pending_pins.pop(checkpoint_step, None)
        if pin is None:
            raise RuntimeError(f"No pending checkpoint pin for step {checkpoint_step}.")
        return pin

    def required_transition_indices(self, fragment_id: str) -> frozenset[int]:
        """Transitions whose data must stay on disk: unconsumed, leased, or pinned by the frontier.

        Derived rather than counted. A reference count rebuilt from the fragment's full start list would
        include transitions consumed before the last checkpoint, which are never acknowledged again and
        would pin their rows for the rest of the epoch.
        """
        with self._lock:
            required = set(self._remaining_by_fragment.get(fragment_id, ()))
            required.update(
                transition_index
                for outstanding_fragment, transition_index in self._outstanding.values()
                if outstanding_fragment == fragment_id
            )
            required.update(self._frontier.get(fragment_id, ()))
            for pin in self._pending_pins.values():
                required.update(pin.get(fragment_id, ()))
            return frozenset(required)

    def fragment(self, fragment_id: str) -> rolling_fragment_plan.TransitionFragment:
        return self._fragments[fragment_id]

    def training_pause_counts(self) -> tuple[int, int]:
        """Return `(ready_transitions, stream_fragments_remaining)` as in `metrics()`, without its cost.

        `RollingFragmentRuntime.wait_until_sampling_safe` reads these before sampling each issue batch,
        while `metrics()` walks every ready fragment's payload objects to total their bytes.
        """
        with self._lock:
            return self._remaining_counts.total, len(self._stream) - self._stream_cursor

    def metrics(self) -> ReadyPoolMetrics:
        with self._lock:
            outstanding_fragment_ids = {fragment_id for fragment_id, _ in self._outstanding.values()}
            ready_ids = tuple(self._fragments_with_remaining | outstanding_fragment_ids)
            ready_fragments = tuple(self._fragments[fragment_id] for fragment_id in ready_ids)
            payload_objects = {
                (
                    object_ref.bucket,
                    object_ref.object_name,
                    object_ref.generation,
                ): object_ref
                for fragment in ready_fragments
                for object_ref in fragment.payload_objects
            }
            return ReadyPoolMetrics(
                ready_fragments=len(ready_ids),
                ready_transitions=self._remaining_counts.total,
                ready_bytes=sum(object_ref.size_bytes for object_ref in payload_objects.values()),
                outstanding_leases=len(self._outstanding),
                stream_fragments_remaining=len(self._stream) - self._stream_cursor,
                window_rolls=self._window_rolls,
            )

    def update_refill_cycle(self, ready_transitions: int, thresholds: CacheThresholds) -> bool:
        """Update refill hysteresis and count transitions into new rolling windows."""
        with self._lock:
            if ready_transitions >= thresholds.target_transitions:
                self._refill_active = False
                self._initial_window_filled = True
            elif ready_transitions < thresholds.low_transitions and not self._refill_active:
                self._refill_active = True
                if self._initial_window_filled:
                    self._window_rolls += 1
            return self._refill_active

    @property
    def _state_version(self) -> int:
        return _EXACT_RESUME_SAMPLER_STATE_VERSION if self._replay_prefetched else _SAMPLER_STATE_VERSION

    def snapshot(self, *, checkpoint_step: int | None = None) -> dict[str, object]:
        """Serialize state; outstanding prefetched transitions are requeued on restore.

        With `checkpoint_step`, the snapshot's survivors stay on disk, like the committed frontier's, until
        `advance_frontier(checkpoint_step)` or `release_pending_pin(checkpoint_step)`. A checkpoint written in the
        background needs this: transitions acknowledged after the snapshot are still ones a resume from it requeues.
        """
        with self._lock:
            remaining = {fragment_id: list(indices) for fragment_id, indices in self._remaining_by_fragment.items()}
            for fragment_id, transition_index in self._outstanding.values():
                remaining[fragment_id].append(transition_index)
            if checkpoint_step is not None:
                if checkpoint_step in self._pending_pins:
                    raise RuntimeError(f"Checkpoint step {checkpoint_step} already holds a pending pin.")
                self._pending_pins[checkpoint_step] = {
                    fragment_id: frozenset(indices) for fragment_id, indices in remaining.items() if indices
                }
            payload = {
                "version": self._state_version,
                "catalog_id": self._catalog_id,
                "stream": list(self._stream),
                "stream_cursor": self._stream_cursor,
                "remaining_by_fragment": remaining,
                "rng_state": self._rng.bit_generator.state,
                "window_rolls": self._window_rolls,
                "initial_window_filled": self._initial_window_filled,
                "refill_active": self._refill_active,
            }
            if self._replay_prefetched:
                payload["pending"] = [list(item) for item in (*self._outstanding.values(), *self._replay)]
            return payload

    def restore(self, state: Mapping[str, object]) -> None:
        """Validate and restore a sampler snapshot before runtime file reconciliation."""
        if state.get("version") != self._state_version:
            raise ValueError(f"Unsupported sampler-state version {state.get('version')!r}.")
        if state.get("catalog_id") != self._catalog_id:
            raise ValueError(f"Sampler state catalog {state.get('catalog_id')!r} does not match {self._catalog_id!r}.")
        if tuple(state.get("stream", ())) != self._stream:
            raise ValueError("Sampler state host fragment stream does not match the active epoch plan.")
        cursor = state.get("stream_cursor")
        raw_remaining = state.get("remaining_by_fragment")
        rng_state = state.get("rng_state")
        window_rolls = state.get("window_rolls", 0)
        initial_window_filled = state.get("initial_window_filled", False)
        refill_active = state.get("refill_active", True)
        if type(cursor) is not int or not 0 <= cursor <= len(self._stream):
            raise ValueError(f"Invalid sampler stream cursor {cursor!r}.")
        if not isinstance(raw_remaining, dict) or not isinstance(rng_state, dict):
            raise ValueError("Sampler state has invalid remaining-transition or RNG data.")
        if type(window_rolls) is not int or window_rolls < 0:
            raise ValueError(f"Invalid sampler window-roll count {window_rolls!r}.")
        if type(initial_window_filled) is not bool or type(refill_active) is not bool:
            raise ValueError("Sampler state has invalid refill-cycle data.")
        restored: dict[str, list[int]] = {}
        for fragment_id, raw_indices in raw_remaining.items():
            if (
                not isinstance(fragment_id, str)
                or fragment_id not in self._fragments
                or not isinstance(raw_indices, list)
            ):
                raise ValueError(f"Invalid sampler fragment state for {fragment_id!r}.")
            if any(type(index) is not int for index in raw_indices):
                raise ValueError(f"Invalid remaining transition indices for fragment {fragment_id}.")
            indices = list(raw_indices)
            fragment_size = self._fragments[fragment_id].num_transitions
            if len(indices) != len(set(indices)) or any(not 0 <= index < fragment_size for index in indices):
                raise ValueError(f"Invalid remaining transition indices for fragment {fragment_id}.")
            restored[fragment_id] = indices
        if set(restored) != set(self._stream[:cursor]):
            raise ValueError("Sampler state must contain exactly the activated fragment prefix.")
        replay: list[tuple[str, int]] = []
        if self._replay_prefetched:
            pending = state.get("pending")
            if not isinstance(pending, list):
                raise ValueError("Exact-resume sampler state has no pending-transition list.")
            for item in pending:
                if not isinstance(item, list) or len(item) != 2:
                    raise ValueError("Invalid pending transition in sampler state.")
                fragment_id, index = item
                if (
                    not isinstance(fragment_id, str)
                    or type(index) is not int
                    or index not in restored.get(fragment_id, ())
                ):
                    raise ValueError("Pending transition is absent from the restored ready pool.")
                replay.append((fragment_id, index))
            if len(set(replay)) != len(replay):
                raise ValueError("Sampler state repeats a pending transition.")
        with self._lock:
            self._replay = collections.deque(replay)
            self._stream_cursor = cursor
            self._remaining_by_fragment = {}
            self._fragment_ids_by_position = []
            self._position_by_fragment_id = {}
            self._remaining_counts = _PrefixSumTree(len(self._stream))
            self._fragments_with_remaining = set()
            # Draws index fragments by activation order. Exact resume must reproduce the uninterrupted run's
            # order, which is stream order; the default path keeps the saved state's order, so a resumed run draws
            # the sequence it would have drawn from that state.
            activation_order = self._stream[:cursor] if self._replay_prefetched else tuple(restored)
            for fragment_id in activation_order:
                self._activate(fragment_id, restored[fragment_id])
            self._outstanding = {}
            self._frontier = {}
            self._pending_pins = {}
            self._window_rolls = window_rolls
            self._initial_window_filled = initial_window_filled
            self._refill_active = refill_active
            self._rng.bit_generator.state = rng_state


def effective_high_bytes(thresholds: CacheThresholds, *, free_bytes: int, ready_bytes: int) -> int:
    """Return the ready-pool byte ceiling the filesystem can actually honour.

    `high_bytes` on its own is a configured bound derived from disk capacity, which says nothing about
    the space held by everything outside the cache. What the pool may occupy is what it already holds
    plus what is still free, less the headroom and concurrent-allocation reserve that must stay
    unallocated. Deriving this live also keeps it correct on resume, where the pool's own bytes are
    already absent from the free count.
    """
    available = free_bytes + ready_bytes - required_free_bytes(thresholds)
    return max(0, min(thresholds.high_bytes, available))


def required_free_bytes(thresholds: CacheThresholds) -> int:
    """Return the floor plus space reserved for concurrent non-cache allocations."""
    return thresholds.mandatory_free_bytes + thresholds.concurrent_allocation_reserve_bytes


def should_refill(
    metrics: ReadyPoolMetrics,
    thresholds: CacheThresholds,
    *,
    free_bytes: int,
    refill_active: bool,
) -> bool:
    """Return whether staging should continue under transition and disk thresholds."""
    if free_bytes < required_free_bytes(thresholds):
        return False
    transition_limit = thresholds.target_transitions if refill_active else thresholds.low_transitions
    ceiling = effective_high_bytes(thresholds, free_bytes=free_bytes, ready_bytes=metrics.ready_bytes)
    return metrics.ready_transitions < transition_limit and metrics.ready_bytes < ceiling


def requires_training_pause(
    *, ready_transitions: int, stream_fragments_remaining: int, thresholds: CacheThresholds
) -> bool:
    """Require a pause instead of silently training from a collapsed shuffle pool."""
    return ready_transitions < thresholds.emergency_transitions and stream_fragments_remaining > 0


class RollingFragmentRuntime:
    """Background refill loop for one host's deterministic fragment stream."""

    def __init__(
        self,
        layout: FragmentCacheLayout,
        sampler: ReadyPoolSampler,
        artifacts: FragmentArtifactStore,
        thresholds: CacheThresholds,
    ) -> None:
        self._layout = layout
        self._sampler = sampler
        self._artifacts = artifacts
        self._thresholds = thresholds
        self._condition = threading.Condition()
        self._allocated_bytes_lock = threading.Lock()
        self._cached_allocated_bytes: int | None = None
        self._allocated_bytes_measured_at = 0.0
        self._stop_requested = False
        self._failure: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._prestage_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_PRESTAGE_THREADS, thread_name_prefix="fragment-prestage"
        )
        # Fragments whose payloads are being or have been fetched ahead of the refill loop, with the staging
        # bytes each was admitted with. Only the refill thread reads or writes it.
        self._prestaged: dict[str, tuple[concurrent.futures.Future[None], int]] = {}

    def _prestage_upcoming_fragments(self, *, free_bytes: int) -> None:
        """Start fetching the payloads of the fragments after the next one, as far as free space allows.

        A fragment still being fetched holds its staging estimate against the free space, so fetching ahead
        cannot take the filesystem below the floor the refill loop keeps.
        """
        reserved_bytes = sum(staging_bytes for future, staging_bytes in self._prestaged.values() if not future.done())
        for fragment_id in self._sampler.upcoming_stream_fragment_ids(_PRESTAGE_FRAGMENTS_AHEAD + 1)[1:]:
            if fragment_id in self._prestaged:
                continue
            staging_bytes = self._fragment_staging_bytes(fragment_id)
            if free_bytes - reserved_bytes - staging_bytes < required_free_bytes(self._thresholds):
                return
            reserved_bytes += staging_bytes
            self._prestaged[fragment_id] = (
                self._prestage_executor.submit(self._artifacts.prestage, fragment_id),
                staging_bytes,
            )

    def _await_prestage(self, fragment_id: str) -> None:
        """Wait for `fragment_id`'s payloads if they are being fetched ahead, and surface a failed fetch.

        Running out of space is left to `materialize`, whose caller rolls the fragment back and retries.
        """
        prestaged = self._prestaged.pop(fragment_id, None)
        if prestaged is None:
            return
        future, _ = prestaged
        try:
            future.result()
        except OSError as error:
            if error.errno != errno.ENOSPC:
                raise

    def checkpoint_committed(self) -> None:
        """Wake refill after the coordinator advances and retires the durable frontier."""
        with self._condition:
            self._condition.notify_all()

    def metrics(self) -> ReadyPoolMetrics:
        """Return sampler counts with a recent allocated-block footprint."""
        return dataclasses.replace(self._sampler.metrics(), ready_bytes=self._allocated_bytes())

    def _allocated_bytes(self, *, force: bool = False) -> int:
        """Measure allocated blocks at a bounded cadence without holding the runtime condition."""
        with self._allocated_bytes_lock:
            now = time.monotonic()
            if (
                force
                or self._cached_allocated_bytes is None
                or now - self._allocated_bytes_measured_at >= _ALLOCATED_BYTES_SCAN_INTERVAL_SECONDS
            ):
                self._cached_allocated_bytes = self._layout.allocated_bytes()
                self._allocated_bytes_measured_at = time.monotonic()
            return self._cached_allocated_bytes

    def _allocated_bytes_cache_is_current(self) -> bool:
        with self._allocated_bytes_lock:
            return self._cached_allocated_bytes is not None and (
                time.monotonic() - self._allocated_bytes_measured_at < _ALLOCATED_BYTES_SCAN_INTERVAL_SECONDS
            )

    def _invalidate_allocated_bytes(self) -> None:
        """Require a fresh measurement after an operation that can allocate cache blocks."""
        with self._allocated_bytes_lock:
            self._cached_allocated_bytes = None

    def prune_out_of_plan_fragments(self) -> tuple[str, ...]:
        """Remove ready directories that cannot be activated by this host plan."""
        if not self._layout.ready.is_dir():
            return ()
        planned = self._sampler.planned_fragment_ids()
        removed = []
        for fragment_path in self._layout.ready.iterdir():
            if fragment_path.name not in planned:
                self._artifacts.evict(fragment_path.name)
                removed.append(fragment_path.name)
        return tuple(sorted(removed))

    def clear_uncheckpointed_fragments(self) -> None:
        """Clear staged fragment state before starting a sampler without a checkpoint."""
        self._layout.initialize()
        for path in tuple(self._layout.ready.iterdir()):
            self._artifacts.evict(path.name)
        for path in self._layout.incoming.iterdir():
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()

    def start(self) -> None:
        self._layout.initialize()
        self.prune_out_of_plan_fragments()
        if self._thread is not None:
            raise RuntimeError("Rolling fragment runtime is already started.")
        self._thread = threading.Thread(target=self._refill_loop, name="fragment-refill", daemon=True)
        self._thread.start()

    def _refill_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._stop_requested:
                        return
                sampler_metrics = self._sampler.metrics()
                if sampler_metrics.stream_fragments_remaining == 0:
                    return
                refill_active = self._sampler.update_refill_cycle(
                    sampler_metrics.ready_transitions,
                    self._thresholds,
                )
                transition_limit = (
                    self._thresholds.target_transitions if refill_active else self._thresholds.low_transitions
                )
                if sampler_metrics.ready_transitions >= transition_limit:
                    with self._condition:
                        self._condition.wait(timeout=1.0)
                    continue
                fragment_id = self._sampler.next_stream_fragment_id()
                if fragment_id is None:
                    return
                next_fragment_bytes = self._fragment_staging_bytes(fragment_id)
                evicted_video_keys = self._artifacts.reserve_fragment_staging(next_fragment_bytes)
                allocation_measurement_was_cached = self._allocated_bytes_cache_is_current()
                metrics = dataclasses.replace(
                    sampler_metrics,
                    ready_bytes=self._allocated_bytes(force=bool(evicted_video_keys)),
                )
                free_bytes = self._layout.free_bytes()
                refill_allowed = should_refill(
                    metrics,
                    self._thresholds,
                    free_bytes=free_bytes,
                    refill_active=refill_active,
                )
                if not refill_allowed and metrics.ready_transitions < self._thresholds.emergency_transitions:
                    metrics = dataclasses.replace(
                        sampler_metrics,
                        ready_bytes=self._allocated_bytes(force=True),
                    )
                    allocation_measurement_was_cached = False
                    free_bytes = self._layout.free_bytes()
                    refill_allowed = should_refill(
                        metrics,
                        self._thresholds,
                        free_bytes=free_bytes,
                        refill_active=refill_active,
                    )
                    if not refill_allowed:
                        ceiling = effective_high_bytes(
                            self._thresholds,
                            free_bytes=free_bytes,
                            ready_bytes=metrics.ready_bytes,
                        )
                        raise OSError(
                            "Rolling-fragment cache cannot reach its emergency threshold: "
                            f"{metrics.ready_transitions:,} ready transitions occupy "
                            f"{metrics.ready_bytes:,} allocated bytes with {free_bytes:,} bytes free, "
                            f"against a ceiling of {ceiling:,} bytes, mandatory headroom of "
                            f"{self._thresholds.mandatory_free_bytes:,} bytes, and concurrent-allocation reserve of "
                            f"{self._thresholds.concurrent_allocation_reserve_bytes:,} bytes."
                        )
                if not refill_allowed:
                    with self._condition:
                        self._condition.wait(timeout=1.0)
                    continue
                if allocation_measurement_was_cached:
                    metrics = dataclasses.replace(
                        sampler_metrics,
                        ready_bytes=self._allocated_bytes(force=True),
                    )
                    free_bytes = self._layout.free_bytes()
                ceiling = effective_high_bytes(
                    self._thresholds,
                    free_bytes=free_bytes,
                    ready_bytes=metrics.ready_bytes,
                )
                if metrics.ready_bytes + next_fragment_bytes > ceiling:
                    if metrics.ready_transitions < self._thresholds.emergency_transitions:
                        raise OSError(
                            "Rolling-fragment cache cannot reach its emergency threshold: "
                            f"{metrics.ready_transitions:,} ready transitions occupy "
                            f"{metrics.ready_bytes:,} bytes and the next fragment needs "
                            f"{next_fragment_bytes:,} more, against a ceiling of {ceiling:,} bytes. "
                            f"The configured thresholds do not fit this disk."
                        )
                    with self._condition:
                        self._condition.wait(timeout=1.0)
                    continue
                fragment_was_ready = self._layout.fragment_is_ready(fragment_id)
                self._prestage_upcoming_fragments(free_bytes=free_bytes - next_fragment_bytes)
                self._await_prestage(fragment_id)
                try:
                    self._materialize_complete_fragment(fragment_id)
                except OSError as error:
                    if error.errno != errno.ENOSPC:
                        raise
                    self._rollback_staging(fragment_id, fragment_was_ready=fragment_was_ready)
                    logging.warning(
                        "Rolled back fragment %s after staging exhausted the cache filesystem.",
                        fragment_id,
                    )
                    with self._condition:
                        self._condition.wait(timeout=1.0)
                    continue
                free_bytes_after_staging = self._layout.free_bytes()
                if free_bytes_after_staging < required_free_bytes(self._thresholds):
                    free_bytes_after_rollback = self._rollback_staging(
                        fragment_id,
                        fragment_was_ready=fragment_was_ready,
                    )
                    logging.warning(
                        "Rolled back fragment %s because staging left %s free bytes, below the required %s bytes "
                        "(%s mandatory plus %s reserved for concurrent allocations); rollback restored %s bytes free.",
                        fragment_id,
                        f"{free_bytes_after_staging:,}",
                        f"{required_free_bytes(self._thresholds):,}",
                        f"{self._thresholds.mandatory_free_bytes:,}",
                        f"{self._thresholds.concurrent_allocation_reserve_bytes:,}",
                        f"{free_bytes_after_rollback:,}",
                    )
                    with self._condition:
                        self._condition.wait(timeout=1.0)
                    continue
                self._sampler.mark_next_fragment_ready(fragment_id)
                with self._condition:
                    self._condition.notify_all()
        except BaseException as error:
            with self._condition:
                self._failure = error
                self._condition.notify_all()

    def raise_if_failed(self) -> None:
        with self._condition:
            if self._failure is not None:
                raise RuntimeError("Rolling fragment refill failed.") from self._failure

    def wait_for_startup(self, *, timeout_seconds: float) -> None:
        """Wait for the target shuffle window or the complete remaining stream."""
        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            while True:
                if self._failure is not None:
                    raise RuntimeError("Rolling fragment refill failed during startup.") from self._failure
                metrics = self._sampler.metrics()
                if (
                    metrics.ready_transitions >= self._thresholds.target_transitions
                    or metrics.stream_fragments_remaining == 0
                ):
                    return
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise TimeoutError(
                        f"Rolling fragment startup timed out with {metrics.ready_transitions} ready transitions."
                    )
                self._condition.wait(timeout=min(1.0, remaining_seconds))

    def restore(self, state: Mapping[str, object]) -> None:
        """Restore the sampler and reconcile each checkpoint survivor within staging headroom."""
        self._layout.initialize()
        self._sampler.restore(state)
        raw_remaining = state.get("remaining_by_fragment")
        assert isinstance(raw_remaining, dict)
        checkpoint_fragment_ids = set(raw_remaining)
        stale_fragment_ids = tuple(
            fragment_path.name
            for fragment_path in self._layout.ready.iterdir()
            if fragment_path.name not in checkpoint_fragment_ids
        )
        empty_fragment_ids = tuple(fragment_id for fragment_id, remaining in raw_remaining.items() if not remaining)
        self.evict_consumed((*stale_fragment_ids, *empty_fragment_ids))
        deletable, _ = self._sampler.advance_frontier()
        self.evict_consumed(deletable)

        missing_fragment_ids = []
        for fragment_id, remaining in raw_remaining.items():
            assert isinstance(fragment_id, str)
            assert isinstance(remaining, list)
            if not remaining:
                continue
            if not (self._layout.fragment_is_ready(fragment_id) and self._artifacts.is_staged(fragment_id)):
                missing_fragment_ids.append(fragment_id)
        self.evict_consumed(tuple(missing_fragment_ids))

        # Measuring allocated blocks walks the whole cache tree, so measuring before every fragment would
        # make restaging quadratic in the fragment count (about 45 minutes for 3,000 fragments). Fragments
        # restaged since the last measurement are charged their staging estimates, which bound their
        # footprint from above, and the tree is re-measured only when that bound would cross the ceiling.
        # A refusal is therefore always based on a fresh measurement.
        measured_ready_bytes = self._allocated_bytes(force=True)
        charged_staging_bytes = 0
        for fragment_id in missing_fragment_ids:
            staging_bytes = self._fragment_staging_bytes(fragment_id)
            free_bytes = self._layout.free_bytes()
            ready_bytes = measured_ready_bytes + charged_staging_bytes
            ceiling = effective_high_bytes(self._thresholds, free_bytes=free_bytes, ready_bytes=ready_bytes)
            if charged_staging_bytes and ready_bytes + staging_bytes > ceiling:
                measured_ready_bytes = self._allocated_bytes(force=True)
                charged_staging_bytes = 0
                ready_bytes = measured_ready_bytes
                ceiling = effective_high_bytes(self._thresholds, free_bytes=free_bytes, ready_bytes=ready_bytes)
            if ready_bytes + staging_bytes > ceiling:
                raise OSError(
                    f"Cannot restage fragment {fragment_id}: {ready_bytes:,} allocated cache bytes plus "
                    f"{staging_bytes:,} staging bytes exceed the {ceiling:,}-byte ceiling."
                )
            self._artifacts.materialize(fragment_id)
            self._invalidate_allocated_bytes()
            charged_staging_bytes += staging_bytes
            if not self._layout.fragment_is_ready(fragment_id) or not self._artifacts.is_staged(fragment_id):
                raise RuntimeError(f"Could not reconcile cached fragment {fragment_id}.")
            free_bytes_after_reconciliation = self._layout.free_bytes()
            if free_bytes_after_reconciliation < required_free_bytes(self._thresholds):
                self._rollback_staging(fragment_id, fragment_was_ready=False)
                raise OSError(
                    f"Restaging fragment {fragment_id} left {free_bytes_after_reconciliation:,} free bytes after "
                    f"reconciliation, below the required {required_free_bytes(self._thresholds):,} bytes; the "
                    "restaged fragment was rolled back."
                )
        self.checkpoint_committed()

    def _fragment_staging_bytes(self, fragment_id: str) -> int:
        estimated = self._artifacts.estimated_staging_bytes(fragment_id)
        if type(estimated) is not int or estimated < 0:
            raise ValueError(f"Invalid staging-byte estimate {estimated!r} for fragment {fragment_id}.")
        return estimated

    def _rollback_staging(self, fragment_id: str, *, fragment_was_ready: bool) -> int:
        """Remove artifacts created by an uncommitted staging attempt and return live free bytes."""
        if not fragment_was_ready:
            self._artifacts.evict(fragment_id)
            self._invalidate_allocated_bytes()
        return self._layout.free_bytes()

    def _materialize_complete_fragment(self, fragment_id: str) -> None:
        """Materialize a fragment and reject a stale partial copy before activation."""
        self._artifacts.materialize(fragment_id)
        self._invalidate_allocated_bytes()
        if self._layout.fragment_is_ready(fragment_id) and self._artifacts.is_staged(fragment_id):
            return
        self._artifacts.evict(fragment_id)
        self._artifacts.materialize(fragment_id)
        self._invalidate_allocated_bytes()
        if not self._layout.fragment_is_ready(fragment_id) or not self._artifacts.is_staged(fragment_id):
            raise RuntimeError(f"Materializer did not publish a complete fragment {fragment_id}.")

    def wait_until_sampling_safe(self, *, timeout_seconds: float) -> None:
        """Block until the ready pool reaches `emergency_transitions` or no stream fragments remain to stage.

        Raises TimeoutError after `timeout_seconds`, and RuntimeError if refill has failed.
        """
        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            while True:
                if self._failure is not None:
                    raise RuntimeError("Rolling fragment refill failed while training waited.") from self._failure
                ready_transitions, stream_fragments_remaining = self._sampler.training_pause_counts()
                if not requires_training_pause(
                    ready_transitions=ready_transitions,
                    stream_fragments_remaining=stream_fragments_remaining,
                    thresholds=self._thresholds,
                ):
                    return
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise TimeoutError("Rolling fragment ready pool remained below the emergency threshold.")
                self._condition.notify_all()
                self._condition.wait(timeout=min(1.0, remaining_seconds))

    def evict_consumed(self, fragment_ids: tuple[str, ...]) -> None:
        for fragment_id in fragment_ids:
            self._artifacts.evict(fragment_id)
        with self._condition:
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._stop_requested = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._prestage_executor.shutdown(wait=True, cancel_futures=True)
        self.raise_if_failed()
