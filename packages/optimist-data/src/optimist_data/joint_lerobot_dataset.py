"""Joint LeRobot dataset that aggregates multiple BaseLeRobotRlDataset instances.

Each sub-dataset:

- Owns its raw column layout, camera names, video composites, text embedding
  directory and so on.
- Applies its own ``unified_action_space_mapping`` / ``unified_state_mapping`` so
  every ``__getitem__`` already returns the joint loader's common shape (e.g.
  20D actions / 16D state for the bimanual space).

``JointLeRobotDataset`` itself is the lightest possible composition layer: it is
a ``ConcatDataset`` (so ``__len__`` / ``__getitem__`` / ``cumulative_sizes`` come
for free) plus per-sub mixing weights. ``make_sampler`` returns a
``_BalancedConcatSampler`` that realises the requested per-sub mixing ratio
(see that class for why ``WeightedRandomSampler`` is unusable here).

Validation iteration visits each sub-dataset in configuration order through its
``iter_trajectories`` / ``iter_validation_samples`` methods so callers that
expect a ``BaseLeRobotRlDataset``-shaped interface continue to work.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch.utils.data

import optimist_core.array_typing as at
import optimist_core.unified_state_action_spaces as state_action_spaces

# Episode reads each norm-stats leaf iterator keeps in flight while the round-robin holds every
# leaf's iterator open at once.
_ROUND_ROBIN_LEAF_PREFETCH_WINDOW = 2

if TYPE_CHECKING:
    from optimist_data.lerobot_rl_dataset import BaseLeRobotRlDataset


class JointLeRobotDataset(torch.utils.data.ConcatDataset):
    """Concatenated wrapper over multiple LeRobot sub-datasets with sampler weights.

    Args:
        sub_datasets: Already-constructed sub-datasets. Each must emit samples in
            the joint loader's common output schema (typically achieved by
            configuring per-sub ``unified_action_space_mapping`` /
            ``unified_state_mapping``).
        sub_weights: Per-sub probability mass (does not have to sum to 1; will be
            normalized). With weights ``[0.5, 0.5]`` the resulting sampler draws
            half its samples from each sub regardless of relative sub size.
        max_episodes_per_sub: Caps the number of episodes streamed per sub during
            `iter_episodes_for_norm_stats` (training/sampling path is unaffected).
            None means "all". Useful for fast norm-stats compute over large
            mixes — the resulting stats are an unbiased estimate when the
            sub-dataset's episode order is shuffled or representative.
        sub_dataset_names: One display name per sub (the loader passes each sub's
            `DataConfig.repo_id`), stamped on validation samples as a per-frame
            `sub_dataset_name` stack so loggers can group each sub's videos under
            its own wandb section. Defaults to `sub0..subN`.
    """

    def __init__(
        self,
        sub_datasets: Sequence[BaseLeRobotRlDataset],
        sub_weights: Sequence[float],
        *,
        max_episodes_per_sub: int | None = None,
        sub_dataset_names: Sequence[str] | None = None,
    ) -> None:
        if not sub_datasets:
            raise ValueError("JointLeRobotDataset requires at least one sub-dataset.")
        if len(sub_datasets) != len(sub_weights):
            raise ValueError(
                f"sub_datasets ({len(sub_datasets)}) and sub_weights ({len(sub_weights)}) length mismatch."
            )
        if sub_dataset_names is None:
            sub_dataset_names = [f"sub{i}" for i in range(len(sub_datasets))]
        if len(sub_dataset_names) != len(sub_datasets):
            raise ValueError(
                f"sub_dataset_names ({len(sub_dataset_names)}) and sub_datasets ({len(sub_datasets)}) length mismatch."
            )
        # Dataset filters can leave a small sub with zero episodes; drop those here
        # (renormalizing) instead of failing the whole joint dataset.
        kept: list[tuple[BaseLeRobotRlDataset, float, str]] = []
        dropped: list[int] = []
        for sub_index, (sub, weight, name) in enumerate(zip(sub_datasets, sub_weights, sub_dataset_names, strict=True)):
            if len(sub) > 0:
                kept.append((sub, weight, name))
            else:
                dropped.append(sub_index)
        if not kept:
            raise ValueError("All sub-datasets are empty on this host; cannot build joint sampling.")
        if dropped:
            logging.warning(
                f"JointLeRobotDataset: dropping empty sub-datasets {dropped} on this host "
                f"(the filter left them empty); sampling from the remaining {len(kept)} sub(s)."
            )
        sub_datasets, sub_weights, sub_dataset_names = zip(*kept, strict=True)

        total = float(sum(sub_weights))
        if total <= 0:
            raise ValueError(f"sub_weights must sum to a positive value, got {total}.")
        normalized = [float(w) / total for w in sub_weights]

        super().__init__(list(sub_datasets))

        self._sub_weights_normalized: tuple[float, ...] = tuple(normalized)
        self._sub_dataset_names: tuple[str, ...] = tuple(sub_dataset_names)
        self._sub_lengths: tuple[int, ...] = tuple(len(d) for d in sub_datasets)
        # Cumulative offsets so `make_sampler` can convert a (sub_idx, local_idx)
        # draw into a global index into this ConcatDataset.
        self._sub_offsets: tuple[int, ...] = (0, *self.cumulative_sizes[:-1])
        self._max_episodes_per_sub = max_episodes_per_sub
        logging.info(
            f"JointLeRobotDataset: {len(sub_datasets)} sub-datasets, "
            f"sizes={list(self._sub_lengths)}, "
            f"weights_normalized={normalized}, "
            f"max_episodes_per_sub={max_episodes_per_sub}"
        )

    @property
    def sub_weights_normalized(self) -> tuple[float, ...]:
        return self._sub_weights_normalized

    @property
    def sub_datasets(self) -> tuple[BaseLeRobotRlDataset, ...]:
        return tuple(self._subs)

    @property
    def sub_dataset_names(self) -> tuple[str, ...]:
        return self._sub_dataset_names

    @property
    def _subs(self) -> list[BaseLeRobotRlDataset]:
        # ConcatDataset stores children as the base `Dataset`; every element here is a
        # BaseLeRobotRlDataset by construction (enforced in __init__).
        return cast("list[BaseLeRobotRlDataset]", self.datasets)

    @staticmethod
    def _tag_sub_dataset_name(samples: Iterator[dict[str, Any]], name: str) -> Iterator[dict[str, Any]]:
        """Attach a per-frame `sub_dataset_name` stack naming the originating sub.

        The stack matches the `repo_id` stack's length so per-frame slicing stays aligned; a
        sample without one gets a single entry (readers take `[0]`).
        """
        for sample in samples:
            length = len(sample["repo_id"]) if "repo_id" in sample else 1
            sample["sub_dataset_name"] = np.array([name] * length, dtype=object)
            yield sample

    def make_sampler(self, num_samples: int, seed: int, *, without_replacement: bool = False) -> _JointSampler:
        """Build a torch Sampler over the joint index space.

        Default (`without_replacement=False`): a `_BalancedConcatSampler` realising the
        per-sub mixing ratio (see that class for why `WeightedRandomSampler` is unusable
        here). `without_replacement=True`: a `_PermutationSampler` — a deterministic
        single-pass permutation that visits each index once and ignores the mixing ratio.
        """
        if without_replacement:
            return _PermutationSampler(num_samples=num_samples, seed=seed)
        return _BalancedConcatSampler(
            sub_lengths=self._sub_lengths,
            sub_offsets=self._sub_offsets,
            sub_weights=self._sub_weights_normalized,
            num_samples=num_samples,
            seed=seed,
        )

    def _validation_sources(self, max_trajectories: int) -> Iterator[tuple[BaseLeRobotRlDataset, int, str]]:
        """Allocate validation trajectories in config order, with at least one per retained sub."""
        if max_trajectories <= 0:
            return
        for sub, weight, name in zip(self._subs, self._sub_weights_normalized, self._sub_dataset_names, strict=True):
            yield sub, max(1, round(max_trajectories * weight)), name

    def iter_trajectories(
        self,
        max_trajectories: int,
        *,
        max_trajectory_frames: int | None = None,
        prediction_stride: int = 1,
        long_trajectory_threshold: int | None = None,
        long_trajectory_stride: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        for sub, cap, name in self._validation_sources(max_trajectories):
            yield from self._tag_sub_dataset_name(
                sub.iter_trajectories(
                    cap,
                    max_trajectory_frames=max_trajectory_frames,
                    prediction_stride=prediction_stride,
                    long_trajectory_threshold=long_trajectory_threshold,
                    long_trajectory_stride=long_trajectory_stride,
                ),
                name,
            )

    def iter_validation_samples(
        self,
        max_trajectories: int,
        max_starts_per_trajectory: int,
        *,
        grid_covered_only: bool = False,
    ) -> Iterator[dict[str, Any]]:
        for sub, cap, name in self._validation_sources(max_trajectories):
            yield from self._tag_sub_dataset_name(
                sub.iter_validation_samples(cap, max_starts_per_trajectory, grid_covered_only=grid_covered_only),
                name,
            )

    # ------------------------------------------------------------------
    # Norm-stats path — round-robin over sub leaves, re-applying each sub's
    # unified mapping.
    # ------------------------------------------------------------------

    def iter_episodes_for_norm_stats(
        self,
    ) -> Iterator[tuple[at.Float[np.ndarray, "frames state_dim"], at.Float[np.ndarray, "frames action_dim"]]]:
        """Yield post-unified-mapping `(state, action)` per episode, across all subs.

        The base-class per-leaf iterator bypasses `__getitem__` (and thus its
        unified-mapping step), so this wrapper re-applies each sub's unified
        mapping here to keep the stats in the joint loader's common space.

        Per-leaf round-robin within each sub: visits every leaf in sub.datasets
        once per round, drops exhausted leaves, stops when each sub has yielded
        `max_episodes_per_sub` total (or all its leaves are exhausted). Prevents
        the bias of consuming the first few leaves entirely while leaving the
        remainder unsampled — which would skew the stats toward the tasks /
        environments / sessions that happen to appear first in discovery order.

        A sub's states are mapped with its `norm_stats_state_mapping`. Subs without a unified mapping pass vectors
        through unchanged. The dimensions of a
        sub's `absent_arms` are NaN, which `compute_norm_stats` leaves out of the stats.
        """
        for sub in self._subs:
            action_mapper = sub.unified_action_space_mapping
            state_mapper = sub.norm_stats_state_mapping
            num_leaves = sub.num_leaves()
            # Every leaf iterator stays live while the rotation runs, so each keeps only a small
            # read window in flight: the round-robin itself already overlaps reads across leaves.
            leaf_iters = [
                sub.iter_episodes_for_norm_stats_one_leaf(ds_idx, prefetch_window=_ROUND_ROBIN_LEAF_PREFETCH_WINDOW)
                for ds_idx in range(num_leaves)
            ]
            yielded = 0
            cap = self._max_episodes_per_sub  # None == unbounded
            while leaf_iters and (cap is None or yielded < cap):
                live_leaf_iters: list[Iterator[tuple[np.ndarray, np.ndarray]]] = []
                for leaf_iter in leaf_iters:
                    episode = next(leaf_iter, None)
                    if episode is None:
                        # Leaf exhausted — drop from rotation.
                        continue
                    state_per_frame, action_per_frame = episode
                    if state_mapper is not None:
                        state_per_frame = state_mapper.apply_mapping_np(state_per_frame)
                    if action_mapper is not None:
                        action_per_frame = action_mapper.apply_mapping_np(action_per_frame)
                    if sub.absent_arms:
                        # NaN marks the arms the sub does not record, so the stats leave them out.
                        assert state_mapper is not None
                        assert action_mapper is not None
                        state_per_frame = _with_absent_arms_as_nan(state_per_frame, state_mapper, sub.absent_arms)
                        action_per_frame = _with_absent_arms_as_nan(action_per_frame, action_mapper, sub.absent_arms)
                    yield state_per_frame, action_per_frame
                    yielded += 1
                    live_leaf_iters.append(leaf_iter)
                    if cap is not None and yielded >= cap:
                        break
                leaf_iters = live_leaf_iters


def _with_absent_arms_as_nan(
    values: at.Float[np.ndarray, "*b dim"],
    mapping: state_action_spaces.ActionSpaceMapping,
    absent_arms: tuple[str, ...],
) -> at.Float[np.ndarray, "*b dim"]:
    """`values` (in `mapping`'s target space) as a float64 copy with the absent arms' dimensions set to NaN."""
    values = np.array(values, dtype=np.float64)
    for arm in absent_arms:
        values[..., mapping.target_spec.arm_dimension_mask(arm)] = np.nan
    return values


class _JointSampler(torch.utils.data.Sampler[int]):
    """Repeated passes over an ordinary joint dataset, including producers without a rolling plan.

    Epoch zero retains the original rank-specific order. Later epochs get separate reproducible
    streams for both weighted sampling and permutations. Individual draws can coincide by design.
    Rolling-fragment plans and latent-queue readers use their own order and resume state.
    """

    def __init__(self, num_samples: int, seed: int) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be > 0, got {num_samples}.")
        self._num_samples = int(num_samples)
        self._seed = int(seed)
        self._epoch = 0
        self._first_index = 0

    def resume_after_batches(self, batches: int, *, local_batch_size: int) -> None:
        """Seek to the next draw, accounting for the incomplete local batch dropped each epoch."""
        if batches < 0 or not 0 < local_batch_size <= self._num_samples:
            raise ValueError(
                f"Invalid sampler position: {batches=} {local_batch_size=} num_samples={self._num_samples}"
            )
        self._epoch, within_epoch = divmod(batches, self._num_samples // local_batch_size)
        self._first_index = within_epoch * local_batch_size

    def _next_epoch(self) -> tuple[np.random.Generator, int]:
        # Adding the epoch to the rank-adjusted seed would replay a neighbouring rank's entire stream.
        spawn_key = () if self._epoch == 0 else (self._epoch,)
        rng = np.random.default_rng(np.random.SeedSequence(self._seed, spawn_key=spawn_key))
        self._epoch += 1
        first_index, self._first_index = self._first_index, 0
        return rng, first_index

    def __len__(self) -> int:
        """Number of draws from the next iterator, excluding an already consumed prefix."""
        return self._num_samples - self._first_index


class _BalancedConcatSampler(_JointSampler):
    """Two-stage sampler over a `ConcatDataset` with sub-level mixing weights.

    Replaces `torch.utils.data.WeightedRandomSampler`, whose `torch.multinomial`
    backend caps at 2^24 = ~16.78M categories. Joint LeRobot datasets blow past
    that limit because each `__getitem__` slot is one frame (AgiBot alone has
    ~10M frames); a flat per-index weight array would hit the cap before the
    sampler could draw a single batch.

    Sampling strategy per draw:
      1. Pick `sub_idx ∈ {0, ..., len(sub_lengths)-1}` with probability
         `sub_weights[sub_idx]` (renormalized inside `np.random.choice`).
      2. Pick `local_idx` uniformly at random in `[0, sub_lengths[sub_idx])`.
      3. Yield the global ConcatDataset index = `sub_offsets[sub_idx] + local_idx`.

    Both stages are O(1) per draw and unbounded in dataset size. Replacement
    is implicit (each draw is independent), matching `WeightedRandomSampler`'s
    `replacement=True` default — the right behaviour for training over
    arbitrarily many epochs.
    """

    def __init__(
        self,
        sub_lengths: Sequence[int],
        sub_offsets: Sequence[int],
        sub_weights: Sequence[float],
        num_samples: int,
        seed: int,
    ) -> None:
        if len(sub_lengths) != len(sub_offsets) or len(sub_lengths) != len(sub_weights):
            raise ValueError(
                f"sub_lengths ({len(sub_lengths)}), sub_offsets ({len(sub_offsets)}), "
                f"sub_weights ({len(sub_weights)}) must all have the same length."
            )
        super().__init__(num_samples, seed)
        if any(n <= 0 for n in sub_lengths):
            raise ValueError(f"All sub_lengths must be > 0, got {sub_lengths}.")
        self._sub_lengths = np.asarray(sub_lengths, dtype=np.int64)
        self._sub_offsets = np.asarray(sub_offsets, dtype=np.int64)
        self._sub_weights = np.asarray(sub_weights, dtype=np.float64)
        # Renormalize defensively — np.random.choice requires sum-to-1.
        self._sub_weights = self._sub_weights / self._sub_weights.sum()

    def __iter__(self) -> Iterator[int]:
        rng, first_index = self._next_epoch()
        sub_choices = rng.choice(len(self._sub_lengths), size=self._num_samples, p=self._sub_weights)
        # One bulk randint per sub, cheaper than a uniform draw per sample.
        local_indices = np.empty(self._num_samples, dtype=np.int64)
        for sub_idx in range(len(self._sub_lengths)):
            mask = sub_choices == sub_idx
            if not mask.any():
                continue
            local_indices[mask] = rng.integers(0, self._sub_lengths[sub_idx], size=int(mask.sum()))
        global_indices = self._sub_offsets[sub_choices] + local_indices
        # The local draws depend on full-epoch source counts, including the consumed prefix.
        yield from global_indices[first_index:].tolist()


class _PermutationSampler(_JointSampler):
    """Visit each index once per full pass, ignoring sub-level mixing weights."""

    def __iter__(self) -> Iterator[int]:
        rng, first_index = self._next_epoch()
        yield from rng.permutation(self._num_samples)[first_index:].tolist()
