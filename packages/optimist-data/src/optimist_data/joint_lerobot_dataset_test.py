"""Tests for `JointLeRobotDataset`.

The joint dataset is a thin `ConcatDataset` subclass; behaviour to verify:
  - `sub_weights_normalized` matches the requested mix regardless of sub sizes
  - `make_sampler`'s `_BalancedConcatSampler` draws sub-A vs sub-B in the
    requested ratio (statistically validated) and scales past the 2^24 cap
  - `make_sampler(without_replacement=True)` visits every index once per epoch
  - `iter_trajectories` / `iter_validation_samples` round-robin across subs
  - Construction-time validation: empty subs, mismatched lengths, etc.
"""

from collections.abc import Iterator
import logging
from typing import Any

import numpy as np
import pytest
import torch.utils.data

import optimist_data.joint_lerobot_dataset as joint_lerobot_dataset


class _FakeSubDataset(torch.utils.data.Dataset):
    """Map-style stand-in for `BaseLeRobotRlDataset` used to test the joint wrapper.

    `__getitem__(i)` returns a dict carrying the sub's tag and the local index so
    tests can assert which sub produced a given sample. Also implements the two
    validation methods expected by `JointLeRobotDataset.iter_trajectories` /
    `iter_validation_samples`.
    """

    def __init__(self, tag: str, length: int) -> None:
        self._tag = tag
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"tag": self._tag, "local_index": index}

    def iter_trajectories(
        self,
        max_trajectories: int,
        *,
        max_trajectory_frames: int | None = None,
        prediction_stride: int = 1,
        long_trajectory_threshold: int | None = None,
        long_trajectory_stride: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        for i in range(min(max_trajectories, self._length)):
            yield {"tag": self._tag, "traj_index": i}

    def iter_validation_samples(
        self, max_trajectories: int, max_starts_per_trajectory: int, *, grid_covered_only: bool = False
    ) -> Iterator[dict[str, Any]]:
        del grid_covered_only
        for i in range(min(max_trajectories, self._length)):
            for s in range(max_starts_per_trajectory):
                yield {"tag": self._tag, "traj_index": i, "start": s}


class TestConstruction:
    def test_rejects_empty_sub_list(self):
        with pytest.raises(ValueError, match="at least one sub-dataset"):
            joint_lerobot_dataset.JointLeRobotDataset([], [])

    def test_rejects_mismatched_lengths(self):
        a = _FakeSubDataset("a", 10)
        with pytest.raises(ValueError, match="length mismatch"):
            joint_lerobot_dataset.JointLeRobotDataset([a], [1.0, 1.0])

    def test_rejects_zero_total_weight(self):
        a, b = _FakeSubDataset("a", 10), _FakeSubDataset("b", 10)
        with pytest.raises(ValueError, match="must sum to a positive value"):
            joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.0, 0.0])

    def test_drops_empty_sub_dataset_on_host(self, caplog):
        # Per-host sharding can leave a small sub with zero episodes on some hosts.
        # That sub is dropped here (with a warning) and its weight renormalized over
        # the survivors, rather than failing the whole pod; other hosts keep it in
        # the global mix.
        a, b = _FakeSubDataset("a", 0), _FakeSubDataset("b", 10)
        with caplog.at_level(logging.WARNING):
            joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [1.0, 1.0])
        assert "dropping empty sub-datasets [0]" in caplog.text
        # Only the non-empty sub survives, so its renormalized weight is 1.0 and the
        # joint length collapses to that sub's 10 frames.
        assert joint.sub_weights_normalized == (1.0,)
        assert len(joint) == 10

    def test_rejects_all_empty_sub_datasets(self):
        a, b = _FakeSubDataset("a", 0), _FakeSubDataset("b", 0)
        with pytest.raises(ValueError, match="All sub-datasets are empty"):
            joint_lerobot_dataset.JointLeRobotDataset([a, b], [1.0, 1.0])


class TestSubMetadata:
    def test_uneven_weights_normalized(self):
        a, b = _FakeSubDataset("a", 10), _FakeSubDataset("b", 30)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [3.0, 1.0])
        # Requested 3:1 mix → 0.75 / 0.25 after normalization.
        np.testing.assert_allclose(joint.sub_weights_normalized, [0.75, 0.25], atol=1e-9)


class TestBalancedSampler:
    """The two-stage sampler that bypasses torch.multinomial's 2^24 cap."""

    def test_sampler_draws_in_requested_ratio_regardless_of_sub_sizes(self):
        # `a` is 10x smaller than `b` yet must receive its requested 75% share. This is the
        # property `WeightedRandomSampler` would have provided if it could handle large
        # category counts.
        a, b = _FakeSubDataset("a", 100), _FakeSubDataset("b", 1000)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [3.0, 1.0])
        sampler = joint.make_sampler(num_samples=20_000, seed=11)
        indices = np.fromiter(iter(sampler), dtype=np.int64, count=20_000)
        # ConcatDataset has 100 + 1000 slots → indices in [0, 1100).
        assert indices.min() >= 0
        assert indices.max() < 1100
        ratio = (indices < 100).sum() / 20_000
        assert 0.73 < ratio < 0.77, f"sub_a draw ratio {ratio:.3f} outside [0.73, 0.77]"

    def test_sampler_handles_very_large_dataset(self):
        # Direct stress test for the 2^24 motivation: build a sampler over a
        # dataset whose total length far exceeds torch.multinomial's cap. The
        # sampler must construct and iterate without raising.
        large_size = 20_000_000  # > 2^24 ≈ 16.78M
        # Use a tiny num_samples so the test stays fast — we're validating that
        # the sampler doesn't materialise a per-index weight array.
        sampler = joint_lerobot_dataset._BalancedConcatSampler(
            sub_lengths=(large_size, large_size),
            sub_offsets=(0, large_size),
            sub_weights=(0.5, 0.5),
            num_samples=100,
            seed=0,
        )
        indices = np.fromiter(iter(sampler), dtype=np.int64, count=100)
        assert indices.min() >= 0
        assert indices.max() < 2 * large_size
        assert len(indices) == 100

    def test_sampler_deterministic_for_same_seed(self):
        a, b = _FakeSubDataset("a", 50), _FakeSubDataset("b", 50)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5])
        ix1 = list(iter(joint.make_sampler(num_samples=200, seed=123)))
        ix2 = list(iter(joint.make_sampler(num_samples=200, seed=123)))
        assert ix1 == ix2

    def test_sampler_different_seeds_differ(self):
        a, b = _FakeSubDataset("a", 50), _FakeSubDataset("b", 50)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5])
        ix1 = list(iter(joint.make_sampler(num_samples=200, seed=1)))
        ix2 = list(iter(joint.make_sampler(num_samples=200, seed=2)))
        assert ix1 != ix2


class TestPermutationSampler:
    """The without-replacement permutation sampler (`without_replacement=True`)."""

    def test_covers_every_index_exactly_once(self):
        a, b = _FakeSubDataset("a", 7), _FakeSubDataset("b", 13)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5])
        sampler = joint.make_sampler(num_samples=20, seed=3, without_replacement=True)
        indices = sorted(iter(sampler))
        # ConcatDataset has 7 + 13 = 20 slots; a permutation visits each once.
        assert indices == list(range(20))

    def test_ignores_mixing_weights(self):
        # `b` is 10x larger than `a`; despite a 50/50 weight the permutation pins
        # each sub's share to its natural size (single-pass coverage), unlike the
        # balanced sampler which would draw them equally.
        a, b = _FakeSubDataset("a", 100), _FakeSubDataset("b", 1000)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5])
        sampler = joint.make_sampler(num_samples=1100, seed=5, without_replacement=True)
        indices = np.fromiter(iter(sampler), dtype=np.int64, count=1100)
        from_a = (indices < 100).sum()
        assert from_a == 100  # all of sub_a's frames, once each

    def test_reshuffles_per_epoch(self):
        # Re-iterating the same sampler (the outer loader's epoch boundary) must
        # yield a different permutation, but one reproducible from the seed: a
        # fresh sampler's first epoch matches the original's first epoch.
        a, b = _FakeSubDataset("a", 50), _FakeSubDataset("b", 50)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5])
        sampler = joint.make_sampler(num_samples=100, seed=2, without_replacement=True)
        epoch0 = list(iter(sampler))
        epoch1 = list(iter(sampler))
        assert epoch0 != epoch1
        assert sorted(epoch1) == list(range(100))  # still a full permutation
        fresh_epoch0 = list(iter(joint.make_sampler(num_samples=100, seed=2, without_replacement=True)))
        assert fresh_epoch0 == epoch0


class TestValidationIteration:
    @pytest.mark.parametrize(("cap", "expected_tags"), [(0, []), (1, ["a", "b"]), (8, ["a"] * 6 + ["b"] * 2)])
    def test_both_validation_iterators_keep_weighted_coverage_after_dropping_empty_subs(self, cap, expected_tags):
        subs = [_FakeSubDataset("a", 20), _FakeSubDataset("empty", 0), _FakeSubDataset("b", 20)]
        joint = joint_lerobot_dataset.JointLeRobotDataset(subs, [3.0, 8.0, 1.0])

        assert [item["tag"] for item in joint.iter_trajectories(cap)] == expected_tags
        samples = joint.iter_validation_samples(cap, max_starts_per_trajectory=2)
        assert [(item["tag"], item["start"]) for item in samples] == [
            (tag, start) for tag in expected_tags for start in (0, 1)
        ]

    def test_validation_iteration_tags_each_frame_with_its_sub_dataset_name(self):
        class _RepoTaggedSub(_FakeSubDataset):
            def iter_trajectories(self, max_trajectories, **kwargs):
                for sample in super().iter_trajectories(max_trajectories, **kwargs):
                    yield {**sample, "repo_id": np.array([self._tag] * 3)}

        a, b = _RepoTaggedSub("a", 4), _FakeSubDataset("b", 4)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5], sub_dataset_names=["robocoin", "abc"])

        trajectories = list(joint.iter_trajectories(2))
        samples = list(joint.iter_validation_samples(2, 1))

        # The stack matches the repo_id stack per frame; a sample without one gets a single entry.
        assert [item["sub_dataset_name"].tolist() for item in trajectories] == [["robocoin"] * 3, ["abc"]]
        assert [str(item["sub_dataset_name"][0]) for item in samples] == ["robocoin", "abc"]

    def test_sub_dataset_names_follow_dropped_empty_subs(self):
        a, empty, c = _FakeSubDataset("a", 4), _FakeSubDataset("empty", 0), _FakeSubDataset("c", 4)
        joint = joint_lerobot_dataset.JointLeRobotDataset(
            [a, empty, c], [1.0, 1.0, 1.0], sub_dataset_names=["a", "e", "c"]
        )

        assert joint.sub_dataset_names == ("a", "c")

    def test_sub_dataset_names_length_must_match(self):
        a, b = _FakeSubDataset("a", 4), _FakeSubDataset("b", 4)
        with pytest.raises(ValueError, match="sub_dataset_names"):
            joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5], sub_dataset_names=["only-one"])

    def test_iter_validation_samples_yields_per_start(self):
        a, b = _FakeSubDataset("a", 4), _FakeSubDataset("b", 4)
        joint = joint_lerobot_dataset.JointLeRobotDataset([a, b], [0.5, 0.5])
        items = list(joint.iter_validation_samples(2, max_starts_per_trajectory=3))
        # Per-sub cap is max(1, round(2 * 0.5)) = 1 trajectory * 3 starts = 3 items per sub.
        tags = [it["tag"] for it in items]
        assert tags.count("a") == tags.count("b")
        # Every item carries `start` in [0, 3).
        assert all(0 <= it["start"] < 3 for it in items)
