"""Coordinate rolling-fragment sampling, caching, and checkpoint state."""

import collections
import concurrent.futures
import pathlib

from etils import epath
from google.cloud import storage

from optimist_data import dataset_shard_plan
from optimist_data.rolling_fragments import cache as rolling_fragment_cache
from optimist_data.rolling_fragments import checkpoint as rolling_fragment_checkpoint
from optimist_data.rolling_fragments import loader as rolling_fragment_loader
from optimist_data.rolling_fragments import plan as rolling_fragment_plan
from optimist_data.rolling_fragments import store as rolling_fragment_store

_IssueBatch = tuple[rolling_fragment_cache.IssuedTransition, ...]
# Issue batches sampled and staged in the background beyond the one being handed out, so a slow staging
# (e.g. a large GCS download) can take this many batches' time before the DataLoader waits for it.
_ISSUE_BATCHES_STAGED_AHEAD = 2


def _host_start_frames_by_source(
    catalog: rolling_fragment_plan.FragmentCatalog, fragment_ids: tuple[str, ...]
) -> dict[dataset_shard_plan.DatasetSourceId, tuple[int, ...]]:
    """Each source's distinct starts across the host's fragments, which the dataset preselects.

    An upsampled start can sit in several of the host's fragments, one per copy index; the dataset
    needs it once, and each fragment still issues it.
    """
    fragments = rolling_fragment_plan.fragment_by_id(catalog)
    starts_by_source_copy: dict[tuple[dataset_shard_plan.DatasetSourceId, int], list[int]] = {}
    for fragment_id in fragment_ids:
        fragment = fragments[fragment_id]
        starts_by_source_copy.setdefault((fragment.source_id, fragment.copy_index), []).extend(fragment.start_frames)
    if any(len(copy_starts) != len(set(copy_starts)) for copy_starts in starts_by_source_copy.values()):
        raise ValueError("Host plan repeats a transition start within a source copy.")
    distinct_starts_by_source: dict[dataset_shard_plan.DatasetSourceId, set[int]] = {
        source_id: set() for source_id in catalog.source_ids
    }
    for (source_id, _), copy_starts in starts_by_source_copy.items():
        distinct_starts_by_source[source_id].update(copy_starts)
    return {source_id: tuple(sorted(source_starts)) for source_id, source_starts in distinct_starts_by_source.items()}


class RollingFragmentPlanCoordinator:
    """Own one process's host assignment and runtime state within an epoch plan."""

    def __init__(
        self,
        *,
        catalog: rolling_fragment_plan.FragmentCatalog,
        plan: rolling_fragment_plan.FragmentEpochPlan | rolling_fragment_plan.HostRuntimeBundle,
        process_index: int,
        local_batch_size: int,
        cache_root: str,
        checkpoint_dir: epath.Path,
        thresholds: rolling_fragment_cache.CacheThresholds,
        sampler_seed: int,
        client: storage.Client | None = None,
        max_connections: int = 8,
        raw_video_cache_bytes: int | None = 0,
        raw_video_backing_cache_root: str | None = None,
        raw_video_backing_cache_bytes: int | None = 0,
        raw_video_backing_cache_minimum_free_bytes: int = 0,
        resume_step: int | None = None,
        dataset_cache_key: str | None = None,
        replay_prefetched: bool = False,
    ) -> None:
        if isinstance(plan, rolling_fragment_plan.HostRuntimeBundle):
            rolling_fragment_plan.validate_host_runtime_bundle(plan)
            if process_index != plan.process_index:
                raise ValueError(
                    f"Process index {process_index} does not match host runtime bundle {plan.process_index}."
                )
            if catalog.catalog_id != plan.catalog_id:
                raise ValueError(f"Runtime catalog {catalog.catalog_id} does not match bundle {plan.catalog_id}.")
            host_plan = plan.host_plan
            minimum_host_transitions = plan.minimum_host_transitions
        else:
            rolling_fragment_plan.validate_epoch_plan_for_catalog(catalog, plan)
            if not 0 <= process_index < len(plan.hosts):
                raise ValueError(f"process_index must be in [0, {len(plan.hosts)}).")
            host_plan = plan.hosts[process_index]
            minimum_host_transitions = min(host.num_transitions for host in plan.hosts)
        if not host_plan.fragment_ids:
            raise ValueError(f"Process {process_index} has no real fragments in epoch plan {plan.plan_id}.")

        self._catalog = catalog
        self._plan = plan
        self._process_index = process_index
        self._checkpoint_dir = checkpoint_dir
        self._host_plan = host_plan
        self._dataset_cache_key = dataset_cache_key
        process_root = pathlib.Path(cache_root).expanduser() / f"process-{process_index:05d}"
        backing_process_root = (
            None
            if raw_video_backing_cache_root is None
            else pathlib.Path(raw_video_backing_cache_root).expanduser() / f"process-{process_index:05d}"
        )
        self._layout = rolling_fragment_cache.FragmentCacheLayout(
            str(process_root), dataloader_reserve_bytes=thresholds.concurrent_allocation_reserve_bytes
        )
        self._store = rolling_fragment_store.FragmentStore(
            self._layout,
            catalog,
            client=client,
            max_connections=max_connections,
            raw_video_cache_bytes=raw_video_cache_bytes,
            minimum_free_bytes=thresholds.mandatory_free_bytes + thresholds.concurrent_allocation_reserve_bytes,
            raw_video_backing_cache_root=backing_process_root,
            raw_video_backing_cache_bytes=raw_video_backing_cache_bytes,
            raw_video_backing_cache_minimum_free_bytes=raw_video_backing_cache_minimum_free_bytes,
        )
        self._sampler = rolling_fragment_cache.ReadyPoolSampler(
            catalog,
            host_plan,
            seed=sampler_seed,
            replay_prefetched=replay_prefetched,
        )
        self._runtime = rolling_fragment_cache.RollingFragmentRuntime(
            self._layout,
            self._sampler,
            self._store,
            thresholds,
        )
        self._num_samples = (minimum_host_transitions // local_batch_size) * local_batch_size
        self._num_batches = self._num_samples // local_batch_size
        self._issue_batch_size = local_batch_size
        self._num_issued = 0
        self._num_consumed = 0
        self._prepared_transitions: collections.deque[rolling_fragment_cache.IssuedTransition] = collections.deque()
        self._video_prepare_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_connections)
        # Torch's DataLoader draws sampler indices on the training-loop thread, so upcoming issue batches are
        # sampled and their videos staged on this background thread while the current one is handed out.
        self._issue_ahead_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fragment-issue-ahead"
        )
        self._upcoming_issue_batches: collections.deque[concurrent.futures.Future[_IssueBatch]] = collections.deque()
        self._resume_step = resume_step
        self._replay_prefetched = replay_prefetched
        self._pending_checkpoint_states: dict[int, rolling_fragment_checkpoint.PreparedProcessState] = {}

    @property
    def total_transitions(self) -> int:
        if isinstance(self._plan, rolling_fragment_plan.HostRuntimeBundle):
            return self._plan.catalog_total_transitions
        return self._catalog.total_transitions

    @property
    def host_transitions(self) -> int:
        return self._host_plan.num_transitions

    @property
    def num_batches(self) -> int:
        return self._num_batches

    @property
    def epoch(self) -> int:
        return self._plan.epoch

    @property
    def epoch_complete(self) -> bool:
        return self._num_consumed == self._num_samples

    @property
    def num_remaining_batches(self) -> int:
        """Batches of this epoch not yet consumed (all of them before a fresh start, fewer after a resume)."""
        return (self._num_samples - self._num_consumed) // self._issue_batch_size

    @property
    def epoch_progress(self) -> float:
        return self.epoch + self._num_consumed / self._num_samples

    @property
    def num_plan_hosts(self) -> int:
        """Number of hosts the epoch plan partitions its fragments across."""
        if isinstance(self._plan, rolling_fragment_plan.HostRuntimeBundle):
            return self._plan.num_hosts
        return len(self._plan.hosts)

    def validate_training_length(
        self, *, num_train_steps: int, require_full_epoch: bool, repeat_epochs: bool = False
    ) -> None:
        """Validate that training will not outlast or unintentionally truncate this finite plan."""
        if self._num_batches == 0:
            raise ValueError("Rolling-fragment plan has no synchronized whole batches.")
        if repeat_epochs:
            if require_full_epoch:
                raise ValueError("Repeating epochs requires require_full_epoch=False.")
            return
        if num_train_steps > self._num_batches:
            raise ValueError(
                f"Rolling-fragment plan contains {self._num_batches:,} synchronized batches, but num_train_steps is "
                f"{num_train_steps:,}; the data iterator would be exhausted before training completes."
            )
        if require_full_epoch and num_train_steps != self._num_batches:
            raise ValueError(
                f"Rolling-fragment plan requires {self._num_batches:,} steps for exact synchronized-plan coverage, "
                f"but num_train_steps is {num_train_steps:,}. Set num_train_steps={self._num_batches} or explicitly "
                "disable rolling_fragment_require_full_epoch for a partial-epoch canary."
            )

    def start(self, *, startup_timeout_seconds: float = 3600.0, wait_for_ready: bool = True) -> None:
        self._store.initialize()
        restoring = self._resume_step is not None
        if restoring:
            state = rolling_fragment_checkpoint.load_process_state(
                self._checkpoint_dir,
                step=self._resume_step,
                process_index=self._process_index,
                plan=self._plan,
            )
            self._runtime.restore(state)
            fragments = rolling_fragment_plan.fragment_by_id(self._catalog)
            remaining = state["remaining_by_fragment"]
            self._num_consumed = sum(
                fragments[fragment_id].num_transitions - len(indices) for fragment_id, indices in remaining.items()
            )
            if self._num_consumed > self._num_samples or self._num_consumed % self._issue_batch_size:
                raise ValueError("Restored rolling-fragment consumption is not a valid whole-batch prefix.")
            if self._num_consumed == self._num_samples and not self._replay_prefetched:
                raise ValueError(
                    f"Resume step {self._resume_step} leaves no batches in a rolling-fragment plan of "
                    f"{self._num_batches:,} batches."
                )
            self._num_issued = self._num_consumed
        else:
            self._runtime.clear_uncheckpointed_fragments()
        self._runtime.start()
        if wait_for_ready:
            self.wait_until_ready(startup_timeout_seconds=startup_timeout_seconds)

    def wait_until_ready(self, *, startup_timeout_seconds: float = 3600.0) -> None:
        """Wait until a fresh or restored sampler has enough materialized transitions."""
        restoring = self._resume_step is not None
        if restoring:
            self._runtime.wait_until_sampling_safe(timeout_seconds=startup_timeout_seconds)
        else:
            self._runtime.wait_for_startup(timeout_seconds=startup_timeout_seconds)

    def issue(self) -> rolling_fragment_cache.IssuedTransition:
        if not self._prepared_transitions:
            while (
                len(self._upcoming_issue_batches) <= _ISSUE_BATCHES_STAGED_AHEAD
                and self._num_issued < self._num_samples
            ):
                batch_size = min(self._issue_batch_size, self._num_samples - self._num_issued)
                self._num_issued += batch_size
                self._upcoming_issue_batches.append(
                    self._issue_ahead_executor.submit(self._sample_and_stage, batch_size)
                )
            if not self._upcoming_issue_batches:
                raise RuntimeError("Rolling-fragment sampler issued more transitions than its finite epoch contains.")
            self._prepared_transitions.extend(self._upcoming_issue_batches.popleft().result())
        return self._prepared_transitions.popleft()

    def _sample_and_stage(self, batch_size: int) -> _IssueBatch:
        self._runtime.wait_until_sampling_safe(timeout_seconds=300.0)
        issued_batch = tuple(self._sampler.sample() for _ in range(batch_size))
        tuple(self._video_prepare_executor.map(self._store.prepare_transition, issued_batch))
        return issued_batch

    def acknowledge(self, lease_ids: tuple[str, ...]) -> None:
        self._retire(*self._sampler.acknowledge_partitioned(lease_ids))
        self._num_consumed += len(lease_ids)
        self._store.release_leases(lease_ids)

    def _retire(self, deletable: tuple[str, ...], still_referenced: tuple[str, ...]) -> None:
        """Delete the fragments nothing references; the still-referenced ones stay whole."""
        del still_referenced
        if deletable:
            self._runtime.evict_consumed(deletable)

    def sampling_spec(self) -> rolling_fragment_loader.RollingFragmentSamplingSpec:
        return rolling_fragment_loader.RollingFragmentSamplingSpec(
            lease_source=self,
            num_samples=self._num_samples - self._num_consumed,
            fragment_cache_root=str(self._layout.root),
            eligible_start_frames_by_source=_host_start_frames_by_source(self._catalog, self._host_plan.fragment_ids),
            dataset_cache_key=self._dataset_cache_key,
        )

    def snapshot_sampler_state(self, checkpoint_step: int) -> dict[str, object]:
        """Snapshot the sampler for a checkpoint, with leased but unacknowledged transitions requeued.

        The snapshot shares no mutable state with the sampler, so it can be passed to `save_checkpoint_state`
        later, even from another thread, while sampling continues. Its data stays on disk until the checkpoint is
        committed or aborted.
        """
        return self._sampler.snapshot(checkpoint_step=checkpoint_step)

    def save_checkpoint_state(self, checkpoint_step: int, *, sampler_state: dict[str, object] | None = None) -> None:
        """Durably write this process's sidecar for `checkpoint_step` and hold it pending commit or abort.

        `sampler_state` defaults to a snapshot taken now. A snapshot passed instead must come from
        `snapshot_sampler_state(checkpoint_step)`, taken after every batch through `checkpoint_step` was acknowledged
        and before any later batch was, since resuming from `checkpoint_step` restores exactly that state. A failed
        write releases the snapshot.
        """
        if checkpoint_step in self._pending_checkpoint_states:
            raise RuntimeError(f"Rolling-fragment checkpoint step {checkpoint_step} is already awaiting commit.")
        if sampler_state is None:
            sampler_state = self.snapshot_sampler_state(checkpoint_step)
        try:
            prepared = rolling_fragment_checkpoint.save_process_state(
                self._checkpoint_dir,
                step=checkpoint_step,
                process_index=self._process_index,
                plan=self._plan,
                sampler_state=sampler_state,
            )
        except Exception:
            self._retire(*self._sampler.release_pending_pin(checkpoint_step))
            raise
        self._pending_checkpoint_states[checkpoint_step] = prepared

    def commit_checkpoint_state(self, checkpoint_step: int) -> None:
        """Advance the retirement frontier to `checkpoint_step`'s saved sampler state.

        Call only once everything a resume from `checkpoint_step` needs is durable.
        """
        if checkpoint_step not in self._pending_checkpoint_states:
            raise RuntimeError(f"Rolling-fragment checkpoint step {checkpoint_step} was not prepared for commit.")
        deletable, still_referenced = self._sampler.advance_frontier(checkpoint_step)
        del self._pending_checkpoint_states[checkpoint_step]
        self._retire(deletable, still_referenced)
        self._runtime.checkpoint_committed()

    def abort_checkpoint_state(self, checkpoint_step: int) -> None:
        """Discard a prepared frontier when the matching model checkpoint was not saved."""
        prepared = self._pending_checkpoint_states.get(checkpoint_step)
        if prepared is None:
            raise RuntimeError(f"Rolling-fragment checkpoint step {checkpoint_step} was not prepared for abort.")
        if prepared.owns_sidecar:
            rolling_fragment_checkpoint.delete_process_state(
                self._checkpoint_dir,
                step=checkpoint_step,
                process_index=self._process_index,
            )
        deletable, still_referenced = self._sampler.release_pending_pin(checkpoint_step)
        del self._pending_checkpoint_states[checkpoint_step]
        self._retire(deletable, still_referenced)

    def delete_committed_checkpoint_state(self, checkpoint_step: int) -> None:
        """Delete this process's sidecar for a committed step that a later committed step supersedes.

        Only a pending `checkpoint_step` is rejected; the caller must ensure a later step has been committed.
        """
        if checkpoint_step in self._pending_checkpoint_states:
            raise RuntimeError(f"Rolling-fragment checkpoint step {checkpoint_step} is still awaiting commit.")
        rolling_fragment_checkpoint.delete_process_state(
            self._checkpoint_dir,
            step=checkpoint_step,
            process_index=self._process_index,
        )

    def metrics(self) -> rolling_fragment_cache.ReadyPoolMetrics:
        return self._runtime.metrics()

    def raw_video_cache_metrics(self) -> rolling_fragment_store.RawVideoCacheMetrics:
        return self._store.raw_video_cache_metrics()

    def fragment_materialization_metrics(self) -> rolling_fragment_store.FragmentMaterializationMetrics:
        return self._store.fragment_materialization_metrics()

    def close(self) -> None:
        if self._pending_checkpoint_states:
            raise RuntimeError("Cannot close rolling-fragment runtime with uncommitted checkpoint state.")
        self._issue_ahead_executor.shutdown(cancel_futures=True)
        self._runtime.close()
        self._video_prepare_executor.shutdown()
