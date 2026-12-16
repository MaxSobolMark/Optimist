import dataclasses
import json
import logging
import types

import numpy as np
import pandas as pd
import pytest

from optimist_core import yam_kinematics
from optimist_data import abc_lerobot_dataset
from optimist_data import lerobot_rl_dataset
from optimist_data import molmo_yam_lerobot_dataset
from optimist_data.data_configs.abc import ABC_RIG_TABLE_VALUE_STATUSES
from optimist_data.data_configs.abc import AbcLeRobotDataConfig


def _write_dataset(
    root,
    num_episodes: int = 20,
    *,
    lengths_by_field: dict[int, int] | None = None,
    bursty_fields: frozenset[int] = frozenset(),
    sixty_hz_fields: frozenset[int] = frozenset(),
) -> str:
    """Write the metadata of the episodes `lengths_by_field` (default: `num_episodes` 10-frame episodes) under `root`,
    and their episode-timing sidecar, logged at a steady 30 Hz except for `bursty_fields` and `sixty_hz_fields`;
    return the sidecar's path."""
    if lengths_by_field is None:
        lengths_by_field = dict.fromkeys(range(num_episodes), 10)
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(json.dumps({"total_episodes": len(lengths_by_field), "fps": 30}))
    _write_episodes(root, lengths_by_field)
    sidecar = root / "timing.jsonl"
    _write_timing_sidecar(sidecar, lengths_by_field, bursty_fields=bursty_fields, sixty_hz_fields=sixty_hz_fields)
    return str(sidecar)


def _discover_without_timing(root: str, **kwargs) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    """Discovery of a dataset read without its timing sidecar, as the configs that opt out of it read ABC."""
    return abc_lerobot_dataset.discover_abc_specs(root, episode_timing_path=None, **kwargs)


def test_episode_allowlist_restricts_discovery(tmp_path):
    sidecar = _write_dataset(tmp_path)
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps([9, 2, 5, 5]))

    (spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", episode_timing_path=sidecar, episode_allowlist_path=str(allowlist)
    )

    assert spec.keep_episode_indices == (2, 5, 9)


def test_episode_allowlist_intersects_split(tmp_path):
    sidecar = _write_dataset(tmp_path)
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps(list(range(20))))

    (train_spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="train", episode_timing_path=sidecar, episode_allowlist_path=str(allowlist)
    )
    (val_spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="val", episode_timing_path=sidecar, episode_allowlist_path=str(allowlist)
    )

    assert set(train_spec.keep_episode_indices).isdisjoint(val_spec.keep_episode_indices)
    assert set(train_spec.keep_episode_indices) | set(val_spec.keep_episode_indices) == set(range(20))


def test_empty_episode_allowlist_raises(tmp_path):
    sidecar = _write_dataset(tmp_path)
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text("[]")

    with pytest.raises(ValueError, match=r"allowlist.*empty"):
        abc_lerobot_dataset.discover_abc_specs(
            str(tmp_path), episode_timing_path=sidecar, episode_allowlist_path=str(allowlist)
        )


def test_missing_episode_allowlist_raises(tmp_path):
    sidecar = _write_dataset(tmp_path)

    with pytest.raises(FileNotFoundError, match="episode allowlist not found"):
        abc_lerobot_dataset.discover_abc_specs(
            str(tmp_path), episode_timing_path=sidecar, episode_allowlist_path=str(tmp_path / "missing.json")
        )


def test_data_config_forwards_episode_allowlist(tmp_path):
    sidecar = _write_dataset(tmp_path)
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps([1, 4]))
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path), episode_timing_path=sidecar, episode_allowlist_path=str(allowlist)
    )

    (spec,) = factory.resolve_datasets()

    assert spec.keep_episode_indices == (1, 4)


def _write_exclusions(path, fields: list[int]) -> str:
    path.write_text(json.dumps({"episodes": {str(field): "wrist frames miss their rows" for field in fields}}))
    return str(path)


def test_episode_exclusions_drop_positional_ranks_of_gappy_dataset(tmp_path):
    # Fields 1, 3, 4 and 6 are missing, so the excluded field 5 sits at positional rank 2.
    sidecar = _write_dataset(tmp_path, lengths_by_field={0: 100, 2: 120, 5: 90, 7: 80})
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [5])

    (spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", episode_timing_path=sidecar, episode_exclusions_path=exclusions
    )

    assert spec.keep_episode_indices == (0, 1, 3)


def test_episode_exclusions_also_drop_double_rate_episodes(tmp_path):
    sidecar = _write_dataset(
        tmp_path, lengths_by_field={0: 100, 1: 120, 2: 90, 3: 80}, sixty_hz_fields=frozenset({1, 2})
    )

    specs = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path),
        split="all",
        composite_videos=False,
        episode_timing_path=sidecar,
        exclude_mistimed_episodes=True,
        read_double_rate_episodes=True,
        episode_exclusions_path=_write_exclusions(tmp_path / "exclusions.json", [2, 3]),
    )

    assert [spec.keep_episode_indices for spec in specs] == [(0,), (1,)]


def test_episode_exclusions_naming_an_unknown_episode_raise(tmp_path):
    sidecar = _write_dataset(tmp_path, num_episodes=3)

    with pytest.raises(ValueError, match="absent from"):
        abc_lerobot_dataset.discover_abc_specs(
            str(tmp_path),
            episode_timing_path=sidecar,
            episode_exclusions_path=_write_exclusions(tmp_path / "exclusions.json", [3]),
        )


def test_data_config_rejects_explicit_specs_keeping_an_excluded_episode(tmp_path):
    sidecar = _write_dataset(tmp_path, num_episodes=4)
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [2])
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k", repo_id="abc_130k", weight=1.0, root=str(tmp_path), keep_episode_indices=(0, 2)
    )
    factory = AbcLeRobotDataConfig(datasets=(spec,), episode_timing_path=sidecar, episode_exclusions_path=exclusions)

    with pytest.raises(ValueError, match="are excluded by"):
        factory.resolve_datasets()


def test_episode_exclusions_need_the_timing_sidecar(tmp_path):
    _write_dataset(tmp_path, num_episodes=4)
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [1])

    with pytest.raises(ValueError, match="requires episode_timing_path"):
        _discover_without_timing(str(tmp_path), episode_exclusions_path=exclusions)
    discovering = AbcLeRobotDataConfig(
        discover_root=str(tmp_path), reads_without_episode_timing=True, episode_exclusions_path=exclusions
    )
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k", repo_id="abc_130k", weight=1.0, root=str(tmp_path), keep_episode_indices=(0, 1)
    )
    checking = AbcLeRobotDataConfig(
        datasets=(spec,), reads_without_episode_timing=True, episode_exclusions_path=exclusions
    )
    for factory in (discovering, checking):
        with pytest.raises(ValueError, match="episode_exclusions_path needs episode_timing_path"):
            factory.resolve_datasets()


def test_data_config_forwards_episode_exclusions(tmp_path):
    sidecar = _write_dataset(tmp_path, num_episodes=4)
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path),
        episode_timing_path=sidecar,
        episode_exclusions_path=_write_exclusions(tmp_path / "exclusions.json", [0, 3]),
    )

    (spec,) = factory.resolve_datasets()

    assert spec.keep_episode_indices == (1, 2)


_FOUR_EPISODES = {0: 100, 1: 120, 2: 90, 3: 80}


def _write_timed_episodes(root, lengths_by_field: dict[int, int], sixty_hz_fields: frozenset[int] = frozenset()) -> str:
    """Write the metadata of episodes with the given raw ids and lengths, `sixty_hz_fields` of them logged at 60 Hz, and
    their timing sidecar; return the sidecar's path."""
    _write_dataset(root, num_episodes=len(lengths_by_field))
    _write_episodes(root, lengths_by_field)
    sidecar = root / "timing.jsonl"
    _write_timing_sidecar(sidecar, lengths_by_field, bursty_fields=set(), sixty_hz_fields=sixty_hz_fields)
    return str(sidecar)


def _discover_reading_double_rate_episodes(
    root, sidecar: str, **kwargs
) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    return abc_lerobot_dataset.discover_abc_specs(
        str(root),
        split="all",
        composite_videos=False,
        episode_timing_path=sidecar,
        exclude_mistimed_episodes=True,
        read_double_rate_episodes=True,
        **kwargs,
    )


def test_exclusions_that_leave_only_60_hz_episodes_keep_them_in_the_double_rate_spec(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, _FOUR_EPISODES, sixty_hz_fields=frozenset({2, 3}))
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [0, 1])

    (spec,) = _discover_reading_double_rate_episodes(tmp_path, sidecar, episode_exclusions_path=exclusions)

    assert (spec.name, spec.keep_episode_indices, spec.row_rate_hz) == ("abc_130k_double_rate", (2, 3), 60.0)
    assert spec.weight == pytest.approx(1.0)


def test_exclusions_that_leave_only_30_hz_episodes_keep_them_in_the_nominal_spec(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, _FOUR_EPISODES, sixty_hz_fields=frozenset({2, 3}))
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [2, 3])

    (spec,) = _discover_reading_double_rate_episodes(tmp_path, sidecar, episode_exclusions_path=exclusions)

    assert (spec.name, spec.keep_episode_indices, spec.row_rate_hz) == ("abc_130k", (0, 1), None)
    assert spec.weight == pytest.approx(1.0)


def test_exclusions_that_leave_no_episode_of_either_rate_raise(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, _FOUR_EPISODES, sixty_hz_fields=frozenset({2, 3}))
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [0, 1, 2, 3])

    with pytest.raises(ValueError, match="remain after the exclusions"):
        _discover_reading_double_rate_episodes(tmp_path, sidecar, episode_exclusions_path=exclusions)


def test_the_two_rate_groups_weigh_by_the_episodes_they_keep_after_the_exclusions(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, dict.fromkeys(range(6), 100), sixty_hz_fields=frozenset({4, 5}))
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [3])

    thirty_hz, sixty_hz = _discover_reading_double_rate_episodes(tmp_path, sidecar, episode_exclusions_path=exclusions)

    assert (thirty_hz.keep_episode_indices, sixty_hz.keep_episode_indices) == ((0, 1, 2), (4, 5))
    assert (thirty_hz.weight, sixty_hz.weight) == pytest.approx((0.6, 0.4))


def test_a_dataset_recorded_wholly_at_60_hz_is_read_as_one_double_rate_spec(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, _FOUR_EPISODES, sixty_hz_fields=frozenset(_FOUR_EPISODES))

    (spec,) = _discover_reading_double_rate_episodes(tmp_path, sidecar)

    assert (spec.keep_episode_indices, spec.row_rate_hz) == ((0, 1, 2, 3), 60.0)


def test_the_rig_table_can_leave_only_60_hz_episodes_and_raises_when_it_leaves_none(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, _FOUR_EPISODES, sixty_hz_fields=frozenset({2, 3}))
    only_60_hz = _write_rig_table(
        tmp_path / "only_60_hz.parquet",
        [(0, _unknown_rig_row()), (1, _unknown_rig_row()), (2, _rig_row()), (3, _rig_row())],
    )
    # A row for an episode the dataset lacks keeps the status from matching no row.
    none = _write_rig_table(
        tmp_path / "none.parquet", [*((field, _unknown_rig_row()) for field in _FOUR_EPISODES), (9, _rig_row())]
    )
    statuses = ("VERIFIED_LOGGED_POSE",)

    (spec,) = _discover_reading_double_rate_episodes(
        tmp_path, sidecar, rig_table_path=only_60_hz, rig_table_statuses=statuses
    )

    assert (spec.keep_episode_indices, spec.row_rate_hz) == ((2, 3), 60.0)
    with pytest.raises(ValueError, match="admits none of the ABC-130k episodes"):
        _discover_reading_double_rate_episodes(tmp_path, sidecar, rig_table_path=none, rig_table_statuses=statuses)


def test_the_allowlist_can_leave_only_60_hz_episodes_and_raises_when_it_names_none_of_the_dataset(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, _FOUR_EPISODES, sixty_hz_fields=frozenset({2, 3}))
    only_60_hz = tmp_path / "only_60_hz.json"
    only_60_hz.write_text(json.dumps([2, 3]))
    absent = tmp_path / "absent.json"
    absent.write_text(json.dumps([7]))

    (spec,) = _discover_reading_double_rate_episodes(tmp_path, sidecar, episode_allowlist_path=str(only_60_hz))

    assert (spec.keep_episode_indices, spec.row_rate_hz) == ((2, 3), 60.0)
    with pytest.raises(ValueError, match=r"fall outside the 4 episodes"):
        _discover_reading_double_rate_episodes(tmp_path, sidecar, episode_allowlist_path=str(absent))


def test_data_config_rejects_an_explicit_60_hz_spec_keeping_an_excluded_episode(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, {0: 100, 1: 120, 2: 90}, sixty_hz_fields=frozenset({1, 2}))
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [2])
    steady_60_hz_spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k_double_rate",
        repo_id="abc_130k",
        weight=1.0,
        root=str(tmp_path),
        keep_episode_indices=(1, 2),
        row_rate_hz=60.0,
    )
    abc_lerobot_dataset.check_explicit_spec(steady_60_hz_spec, sidecar, None)
    factory = AbcLeRobotDataConfig(
        datasets=(steady_60_hz_spec,), episode_timing_path=sidecar, episode_exclusions_path=exclusions
    )

    with pytest.raises(ValueError, match="are excluded by"):
        factory.resolve_datasets()
    without_the_excluded_episode = dataclasses.replace(steady_60_hz_spec, keep_episode_indices=(1,))
    assert dataclasses.replace(factory, datasets=(without_the_excluded_episode,)).resolve_datasets() == (
        without_the_excluded_episode,
    )


def test_data_config_rejects_an_explicit_spec_keeping_every_episode_when_the_exclusions_name_one(tmp_path):
    sidecar = _write_timed_episodes(tmp_path, {0: 100, 1: 120, 2: 90})
    exclusions = _write_exclusions(tmp_path / "exclusions.json", [1])
    every_episode = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k", repo_id="abc_130k", weight=1.0, root=str(tmp_path), keep_episode_indices=None
    )
    factory = AbcLeRobotDataConfig(
        datasets=(every_episode,), episode_timing_path=sidecar, episode_exclusions_path=exclusions
    )

    with pytest.raises(ValueError, match=r"1 kept ABC-130k episodes \(positional ranks \[1\]\) are excluded by"):
        factory.resolve_datasets()


@pytest.fixture
def filtered_dataset(tmp_path):
    """Six episodes with the gappy raw ids 0, 2, 3, 5, 6 and 9 (ranks 0 to 5), each 10 frames: raw id 3 has no subtask
    annotation, raw id 5 was logged at 60 Hz, and the rig table does not admit raw id 2."""
    annotated = {"length": 10, "action_config": [_segment(0, 5, "Grab")]}
    unannotated = {"length": 10, "action_config": None}
    records_by_field = {0: annotated, 2: annotated, 3: unannotated, 5: annotated, 6: annotated, 9: annotated}
    _write_dataset(tmp_path, num_episodes=len(records_by_field))
    _write_annotated_episodes(tmp_path, records_by_field)
    sidecar = tmp_path / "timing.jsonl"
    _write_timing_sidecar(
        sidecar, dict.fromkeys(records_by_field, 10), bursty_fields=set(), sixty_hz_fields=frozenset({5})
    )
    rig_table = _write_rig_table(
        tmp_path / "rig.parquet",
        [
            (0, _rig_row()),
            (2, _unknown_rig_row()),
            (3, _rig_row()),
            (5, _rig_row()),
            (6, _rig_row()),
            (9, _rig_row()),
        ],
    )
    return types.SimpleNamespace(directory=tmp_path, sidecar=str(sidecar), rig_table=rig_table)


def _discover_filtered(dataset, **kwargs) -> tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...]:
    return abc_lerobot_dataset.discover_abc_specs(
        str(dataset.directory),
        split="all",
        episode_timing_path=dataset.sidecar,
        rig_table_path=dataset.rig_table,
        rig_table_statuses=("VERIFIED_LOGGED_POSE",),
        **kwargs,
    )


def test_exclusions_the_rig_table_the_mistimed_check_and_the_subtask_filter_intersect_on_gappy_raw_ids(
    filtered_dataset,
):
    exclusions = _write_exclusions(filtered_dataset.directory / "exclusions.json", [6])

    (spec,) = _discover_filtered(
        filtered_dataset,
        subtask_annotated_episodes_only=True,
        exclude_mistimed_episodes=True,
        episode_exclusions_path=exclusions,
    )

    # Annotated ranks 0, 1, 3, 4, 5; the 60 Hz rank 3 and the rig table's rank 1 are left out; raw id 6 is rank 4.
    assert spec.keep_episode_indices == (0, 5)


def test_an_episode_the_exclusions_name_need_not_be_left_out_as_mistimed(filtered_dataset):
    directory = filtered_dataset.directory
    excluding_the_60_hz_episode = _write_exclusions(directory / "excluding_raw_5.json", [5])
    excluding_another_episode = _write_exclusions(directory / "excluding_raw_6.json", [6])

    (spec,) = _discover_filtered(filtered_dataset, episode_exclusions_path=excluding_the_60_hz_episode)

    assert spec.keep_episode_indices == (0, 2, 4, 5)
    with pytest.raises(ValueError, match=r"1 of the ABC-130k episodes .* are mistimed \(positional ranks \[3\]\)"):
        _discover_filtered(filtered_dataset, episode_exclusions_path=excluding_another_episode)


def test_discovery_raises_when_the_exclusions_leave_none_of_the_episodes_the_rig_table_admits(filtered_dataset):
    exclusions = _write_exclusions(filtered_dataset.directory / "exclusions.json", [0, 3, 5, 6, 9])

    with pytest.raises(ValueError, match="remain after the exclusions"):
        _discover_filtered(filtered_dataset, exclude_mistimed_episodes=True, episode_exclusions_path=exclusions)


def _write_episodes(root, lengths_by_field: dict[int, int]) -> None:
    lines = [json.dumps({"episode_index": field, "length": length}) for field, length in lengths_by_field.items()]
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")


def _write_timing_sidecar(
    path,
    lengths_by_field: dict[int, int],
    *,
    bursty_fields: frozenset[int] = frozenset(),
    sixty_hz_fields: frozenset[int] = frozenset(),
) -> None:
    lines = []
    for field, length in lengths_by_field.items():
        frame_rate = 60 if field in sixty_hz_fields else 30
        timing = abc_lerobot_dataset.EpisodeTiming(
            episode_index=field,
            num_frames=length,
            median_frame_interval_seconds=1 / frame_rate,
            back_to_back_interval_fraction=0.4 if field in bursty_fields else 0.0,
            real_duration_seconds=(length - 1) / frame_rate,
        )
        lines.append(json.dumps(dataclasses.asdict(timing)))
    path.write_text("\n".join(lines) + "\n")


def test_measure_episode_timing_counts_back_to_back_intervals():
    # Intervals: 33.3 ms, 1 ms (back-to-back), 66.7 ms, 33.3 ms.
    timestamps = np.array([0.0, 1 / 30, 1 / 30 + 0.001, 3 / 30 + 0.001, 4 / 30 + 0.001])

    timing = abc_lerobot_dataset.measure_episode_timing(7, timestamps, fps=30.0)

    assert timing.episode_index == 7
    assert timing.num_frames == 5
    assert timing.back_to_back_interval_fraction == pytest.approx(0.25)
    assert timing.median_frame_interval_seconds == pytest.approx(1 / 30)
    assert timing.real_duration_seconds == pytest.approx(4 / 30 + 0.001)


def test_bursty_timing_exclusion_uses_positional_ranks_of_gappy_dataset(tmp_path):
    # Field index 2 is missing, so field 3 sits at positional rank 2.
    sidecar = _write_dataset(tmp_path, lengths_by_field={0: 100, 1: 120, 3: 90, 4: 80}, bursty_fields=frozenset({3}))

    (spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", exclude_bursty_timing=True, episode_timing_path=sidecar
    )

    assert spec.keep_episode_indices == (0, 1, 3)


def test_real_duration_mismatch_fraction_flags_episodes_recorded_at_60_hz():
    def timing(real_duration_seconds: float) -> abc_lerobot_dataset.EpisodeTiming:
        return abc_lerobot_dataset.EpisodeTiming(
            episode_index=0,
            num_frames=301,
            median_frame_interval_seconds=1 / 30,
            back_to_back_interval_fraction=0.0,
            real_duration_seconds=real_duration_seconds,
        )

    assert timing(10.0).real_duration_mismatch_fraction(30.0) == pytest.approx(0.0)
    assert timing(5.0).real_duration_mismatch_fraction(30.0) == pytest.approx(1.0)
    assert timing(0.0).real_duration_mismatch_fraction(30.0) == float("inf")


def test_mistimed_and_bursty_exclusions_combine_on_positional_ranks_of_gappy_dataset(tmp_path):
    # Field index 2 is missing, so fields 3 and 4 sit at positional ranks 2 and 3.
    sidecar = _write_dataset(
        tmp_path,
        lengths_by_field={0: 100, 1: 120, 3: 90, 4: 80},
        bursty_fields=frozenset({1}),
        sixty_hz_fields=frozenset({4}),
    )

    (mistimed_only,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", exclude_mistimed_episodes=True, episode_timing_path=sidecar
    )
    (both,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path),
        split="all",
        exclude_bursty_timing=True,
        exclude_mistimed_episodes=True,
        episode_timing_path=sidecar,
    )

    assert mistimed_only.keep_episode_indices == (0, 1, 2)
    assert both.keep_episode_indices == (0, 2)


def test_data_config_forwards_mistimed_episode_exclusion(tmp_path):
    sidecar = _write_dataset(tmp_path, lengths_by_field={0: 100, 1: 120, 2: 90}, sixty_hz_fields=frozenset({1}))
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path), exclude_mistimed_episodes=True, episode_timing_path=sidecar
    )

    (spec,) = factory.resolve_datasets()

    assert spec.keep_episode_indices == (0, 2)


def test_timing_sidecar_missing_an_episode_raises(tmp_path):
    sidecar = _write_dataset(tmp_path, lengths_by_field={0: 100, 1: 120, 2: 90})
    _write_timing_sidecar(tmp_path / "timing.jsonl", {0: 100, 1: 120})

    with pytest.raises(ValueError, match="1 dataset episodes missing"):
        abc_lerobot_dataset.discover_abc_specs(str(tmp_path), episode_timing_path=sidecar)


def test_timing_sidecar_with_stale_lengths_raises(tmp_path):
    sidecar = _write_dataset(tmp_path, lengths_by_field={0: 100, 1: 120})
    _write_timing_sidecar(tmp_path / "timing.jsonl", {0: 100, 1: 119})

    with pytest.raises(ValueError, match="length of 1 episodes"):
        abc_lerobot_dataset.discover_abc_specs(str(tmp_path), episode_timing_path=sidecar)


def test_data_config_requires_episode_timing_sidecar(tmp_path):
    _write_dataset(tmp_path)

    with pytest.raises(ValueError, match="needs episode_timing_path"):
        AbcLeRobotDataConfig(discover_root=str(tmp_path)).resolve_datasets()


def test_data_config_forwards_bursty_timing_exclusion(tmp_path):
    sidecar = _write_dataset(tmp_path, lengths_by_field={0: 100, 1: 120, 2: 90}, bursty_fields=frozenset({0, 2}))
    factory = AbcLeRobotDataConfig(discover_root=str(tmp_path), exclude_bursty_timing=True, episode_timing_path=sidecar)

    (spec,) = factory.resolve_datasets()

    assert spec.keep_episode_indices == (1,)


def _write_measured_dataset(root, timestamps_by_field: dict[int, np.ndarray]) -> str:
    """Write the metadata of episodes with the given real frame timestamps, and their timing sidecar as
    `scripts/compute_abc_episode_timing.py` measures it; return the sidecar's path."""
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(json.dumps({"total_episodes": len(timestamps_by_field), "fps": 30}))
    _write_episodes(root, {field: timestamps.size for field, timestamps in timestamps_by_field.items()})
    sidecar = root / "timing.jsonl"
    sidecar.write_text(
        "".join(
            json.dumps(dataclasses.asdict(abc_lerobot_dataset.measure_episode_timing(field, timestamps, fps=30.0)))
            + "\n"
            for field, timestamps in timestamps_by_field.items()
        )
    )
    return str(sidecar)


def _steady_30_hz_timestamps(num_frames: int) -> np.ndarray:
    # Real logs jitter around the 30 Hz grid by a few milliseconds.
    return np.arange(num_frames) / 30 + np.random.default_rng(0).uniform(-0.003, 0.003, num_frames)


def _gap_timestamps(num_frames: int) -> np.ndarray:
    timestamps = np.arange(num_frames) / 30
    timestamps[num_frames // 2 :] += 2.0
    return timestamps


def test_discovery_keeps_steady_30_hz_episodes_unchanged(tmp_path):
    sidecar = _write_measured_dataset(tmp_path, {field: _steady_30_hz_timestamps(300) for field in range(3)})

    (spec,) = abc_lerobot_dataset.discover_abc_specs(str(tmp_path), split="all", episode_timing_path=sidecar)

    assert spec.keep_episode_indices is None


@pytest.mark.parametrize(
    "mistimed_timestamps",
    [np.arange(300) / 60, _gap_timestamps(300)],
    ids=["recorded_at_60_hz", "long_gap"],
)
def test_discovery_refuses_kept_mistimed_episodes(tmp_path, mistimed_timestamps):
    # Field index 2 is missing, so the mistimed field 3 sits at positional rank 2.
    sidecar = _write_measured_dataset(
        tmp_path,
        {0: _steady_30_hz_timestamps(300), 1: _steady_30_hz_timestamps(200), 3: mistimed_timestamps},
    )

    with pytest.raises(ValueError, match=r"1 of the ABC-130k episodes .* are mistimed \(positional ranks \[2\]\)"):
        abc_lerobot_dataset.discover_abc_specs(str(tmp_path), split="all", episode_timing_path=sidecar)
    (spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", exclude_mistimed_episodes=True, episode_timing_path=sidecar
    )

    assert spec.keep_episode_indices == (0, 1)


def test_allowlist_leaving_out_the_mistimed_episode_passes_the_timing_check(tmp_path):
    sidecar = _write_measured_dataset(
        tmp_path, {0: _steady_30_hz_timestamps(300), 1: np.arange(300) / 60, 2: _steady_30_hz_timestamps(300)}
    )
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps([0, 2]))

    (spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", episode_timing_path=sidecar, episode_allowlist_path=str(allowlist)
    )

    assert spec.keep_episode_indices == (0, 2)


def test_data_config_refuses_explicit_specs_keeping_mistimed_episodes(tmp_path):
    sidecar = _write_measured_dataset(tmp_path, {0: _steady_30_hz_timestamps(300), 1: np.arange(300) / 60})
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="abc_130k", repo_id="abc_130k", weight=1.0, root=str(tmp_path))

    with pytest.raises(ValueError, match="are mistimed"):
        AbcLeRobotDataConfig(datasets=(spec,), episode_timing_path=sidecar).resolve_datasets()
    steady_spec = dataclasses.replace(spec, keep_episode_indices=(0,))
    assert AbcLeRobotDataConfig(datasets=(steady_spec,), episode_timing_path=sidecar).resolve_datasets() == (
        steady_spec,
    )


def _segment(start: int, end: int, text: str) -> dict:
    return {"start_frame": start, "end_frame": end, "action_text": text}


def test_subtask_prompt_table_falls_back_to_episode_prompt_for_meta_labels_and_gaps():
    # Episode 0 (frames 0-10): gap, subtask, mistake, subtask. Episode 1 (10-15): unannotated.
    # Episode 2 (15-20): one subtask that stops short of the episode end.
    boundaries = np.array([[0, 10], [10, 15], [15, 20]])
    table = abc_lerobot_dataset.build_subtask_prompt_table(
        boundaries,
        [
            [_segment(2, 5, "Grab the shirt"), _segment(5, 7, "mistake"), _segment(7, 10, "Fold the shirt")],
            None,
            [_segment(0, 3, "Grab the shirt")],
        ],
    )

    prompt_ids = table.prompt_ids(0, 20)
    prompts = [None if prompt_id < 0 else table.prompts[prompt_id] for prompt_id in prompt_ids]

    assert table.prompts == ("Grab the shirt", "Fold the shirt")
    assert prompts == (
        [None, None]
        + ["Grab the shirt"] * 3
        + [None] * 2
        + ["Fold the shirt"] * 3
        + [None] * 5
        + ["Grab the shirt"] * 3
        + [None] * 2
    )
    assert table.prompt_id(12) == abc_lerobot_dataset.EPISODE_PROMPT_ID
    assert [prompt_id for _, _, prompt_id in table.piece_ranges(20)] == [-1, 0, -1, 1, -1, 0, -1]


def test_subtask_prompt_table_applies_prompt_override_and_matches_meta_labels_case_insensitively():
    table = abc_lerobot_dataset.build_subtask_prompt_table(
        np.array([[0, 4]]),
        [[_segment(0, 2, "grab shirt"), _segment(2, 4, "Reset Both Arms")]],
        prompt_override=lambda text: {"grab shirt": "Grab the shirt"}.get(text, text),
    )

    assert table.prompts == ("Grab the shirt",)
    assert table.prompt_ids(0, 4).tolist() == [0, 0, -1, -1]


def test_subtask_prompt_table_rejects_overlapping_segments():
    with pytest.raises(ValueError, match="overlapping or unordered"):
        abc_lerobot_dataset.build_subtask_prompt_table(
            np.array([[0, 10]]), [[_segment(0, 5, "Grab the shirt"), _segment(4, 8, "Fold the shirt")]]
        )


def test_rl_mode_subtask_targets_reject_a_terminal_offset(tmp_path):
    AbcLeRobotDataConfig(discover_root=str(tmp_path), subtask_prompts=True, rl_mode=True)
    with pytest.raises(ValueError, match=r"terminal_offset_seconds=1\.0"):
        AbcLeRobotDataConfig(
            discover_root=str(tmp_path), subtask_prompts=True, rl_mode=True, terminal_offset_seconds=1.0
        )


@pytest.mark.parametrize(
    ("subtask_prompts", "ee_pose_only", "raises"),
    [(False, False, True), (True, False, False), (False, True, False)],
    ids=["plain_molmo_loader", "abc_loader", "per_episode_mount"],
)
def test_forward_kinematics_requires_a_loader_with_the_abc_rig_calibration(
    tmp_path, subtask_prompts, ee_pose_only, raises
):
    def build() -> AbcLeRobotDataConfig:
        return AbcLeRobotDataConfig(
            discover_root=str(tmp_path),
            apply_forward_kinematics=True,
            gripper_types_path=str(tmp_path / "labels.json"),
            subtask_prompts=subtask_prompts,
            ee_pose_only=ee_pose_only,
        )

    if raises:
        with pytest.raises(ValueError, match="rig calibration explicitly"):
            build()
    else:
        build()


Role = abc_lerobot_dataset.SubtaskFrameRole

# Episode 0 (frames 0-14): gap, subtask, two mistakes, subtask, a mistake before an adjust, the adjust, a
# subtask, and a trailing gap. Episode 1 (14-18): unannotated.
_TARGET_BOUNDARIES = np.array([[0, 14], [14, 18]])
_TARGET_ACTION_CONFIGS = [
    [
        _segment(1, 4, "Grab the shirt"),
        _segment(4, 6, "mistake"),
        _segment(6, 7, "Mistake"),
        _segment(7, 10, "Fold the shirt"),
        _segment(10, 11, "mistake"),
        _segment(11, 12, "adjust"),
        _segment(12, 13, "Place the shirt"),
    ],
    None,
]


def test_subtask_target_table_resolves_mistakes_to_the_next_subtask():
    table = abc_lerobot_dataset.build_subtask_target_table(_TARGET_BOUNDARIES, _TARGET_ACTION_CONFIGS)

    prompts = [None if prompt_id < 0 else table.prompts[prompt_id] for prompt_id in table.prompt_ids(0, 18)]
    assert prompts == (
        [None] + ["Grab the shirt"] * 3 + ["Fold the shirt"] * 6 + [None] * 2 + ["Place the shirt"] + [None] * 5
    )
    assert table.roles(0, 18).tolist() == (
        [Role.SKIPPED]
        + [Role.SUBTASK] * 3
        + [Role.MISTAKE] * 3
        + [Role.SUBTASK] * 3
        + [Role.SKIPPED] * 2
        + [Role.SUBTASK]
        + [Role.SKIPPED]
        + [Role.EPISODE] * 4
    )
    assert table.terminal_frames.tolist() == [3, 9, 12, 17]


def test_subtask_target_table_skips_a_mistake_with_no_later_segment():
    table = abc_lerobot_dataset.build_subtask_target_table(
        np.array([[0, 4]]), [[_segment(0, 2, "Grab the shirt"), _segment(2, 4, "mistake")]]
    )

    assert table.roles(0, 4).tolist() == [Role.SUBTASK, Role.SUBTASK, Role.SKIPPED, Role.SKIPPED]
    assert table.terminal_frames.tolist() == [1]


def _subtask_target_dataset(discount: float = 0.5) -> abc_lerobot_dataset.AbcLeRobotDataset:
    dataset = object.__new__(abc_lerobot_dataset.AbcLeRobotDataset)
    dataset._subtask_tables = [
        abc_lerobot_dataset.build_subtask_target_table(_TARGET_BOUNDARIES, _TARGET_ACTION_CONFIGS)
    ]
    dataset._rl_mode = True
    dataset._episode_boundaries = [_TARGET_BOUNDARIES]
    dataset._dataset_fps = [30.0]
    dataset._terminal_offset_seconds = 0.0
    dataset._episode_terminal_frames = [None]
    dataset._terminal_frame_by_ds = [None]
    dataset._action_chunk_size = 4
    dataset._discount = discount
    dataset._reward_scale = 1.0
    dataset._reward_bias = 0.0
    dataset._skip_subtask_instructions = frozenset()
    dataset._keep_subtask_instructions = frozenset()
    return dataset


def test_mistake_frames_count_down_to_the_attempted_subtask():
    dataset = _subtask_target_dataset()
    handle = types.SimpleNamespace(hf_dataset=[None] * 18)

    rewards, dones = dataset._reward_and_done_per_frame(handle, 0)
    mc_returns = dataset._mc_returns_from_reward_done(rewards, dones, 0)

    assert np.flatnonzero(dones).tolist() == [3, 9, 12, 17]
    np.testing.assert_allclose(mc_returns[4:10], [0.5**5, 0.5**4, 0.5**3, 0.5**2, 0.5, 1.0])
    np.testing.assert_allclose(dataset._compute_rl_fields({}, 7, 0), (0.25, True, False))
    np.testing.assert_allclose(dataset._compute_rl_fields({}, 4, 0), (0.0, False, False))
    assert dataset.transition_has_successor(0, 4)
    assert not dataset.transition_has_successor(0, 7)
    assert dataset._transition_successor_mask(0, np.array([4, 7])).tolist() == [True, False]


def test_skipped_frames_are_never_start_frames():
    dataset = _subtask_target_dataset()
    handle = types.SimpleNamespace(hf_dataset=[None] * 18)

    keep_mask = dataset._filter_global_index(handle, None, 0)

    assert np.flatnonzero(~keep_mask).tolist() == [0, 10, 11, 13]


def test_subtask_target_masks_exclude_mistake_steps_from_actions_and_unannotated_episodes_from_value():
    dataset = _subtask_target_dataset()

    def masks(local_idx: int) -> tuple[bool, list[bool]]:
        frame = {"value_target_valid": np.ones((), dtype=bool), "action_is_pad": np.array([False, False, False, True])}
        dataset._apply_subtask_target_masks(frame, 0, local_idx)
        return bool(frame["value_target_valid"]), frame["action_is_pad"].tolist()

    assert masks(2) == (True, [False, False, True, True])
    assert masks(4) == (True, [True, True, True, True])
    assert masks(7) == (True, [False, False, False, True])
    assert masks(14) == (False, [False, False, False, True])


def test_rl_mode_requires_value_target_valid(tmp_path):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="abc_130k", repo_id="abc_130k", weight=1.0)
    with pytest.raises(ValueError, match="mask_value_loss_on_truncation"):
        abc_lerobot_dataset.AbcLeRobotDataset([spec], rl_mode=True, action_chunk_size=4)


def test_gripper_types_keep_every_episode(tmp_path):
    sidecar = _write_dataset(tmp_path, lengths_by_field=dict.fromkeys([3, 10, 11, 40], 10))
    labels = tmp_path / "gripper_types.json"
    labels.write_text(json.dumps({"3": "linear", "10": "unknown", "11": "crank", "40": "linear"}))

    (spec,) = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path), split="all", episode_timing_path=sidecar, gripper_types_path=str(labels)
    )

    assert spec.keep_episode_indices is None


def test_gripper_types_must_cover_every_episode(tmp_path):
    sidecar = _write_dataset(tmp_path, num_episodes=2)
    labels = tmp_path / "gripper_types.json"
    labels.write_text(json.dumps({"0": "linear"}))

    with pytest.raises(ValueError, match="do not match"):
        abc_lerobot_dataset.discover_abc_specs(
            str(tmp_path), split="all", episode_timing_path=sidecar, gripper_types_path=str(labels)
        )


# Episode fields are gappy and listed out of order, so ranks are positions in sorted-field order: fields 0, 1, 3, 4, 5,
# 6, 7 and 9 sit at ranks 0 to 7. Only ranks 0 (a subtask), 4 (an adjust label alone) and 7 (a mistake, then a subtask)
# have a segment inside their length.
_ANNOTATION_EPISODES_BY_FIELD = {
    9: {"length": 12, "action_config": [_segment(1, 4, "mistake"), _segment(4, 9, "Fold the shirt")]},
    0: {"length": 10, "action_config": [_segment(2, 5, "Grab the shirt")]},
    1: {"length": 8},
    3: {"length": 6, "action_config": []},
    4: {"length": 6, "action_config": [_segment(3, 3, "Grab the shirt")]},
    5: {"length": 6, "action_config": [_segment(0, 4, "adjust")]},
    6: {"length": 5, "action_config": [_segment(7, 9, "Grab the shirt")]},
    7: {"length": 6, "action_config": None},
}
_ANNOTATED_RANKS = (0, 4, 7)


def _write_annotated_episodes(root, records_by_field: dict[int, dict]) -> None:
    lines = [json.dumps({"episode_index": field, **record}) for field, record in records_by_field.items()]
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")


def _write_ee_pose_stats(root, fields: list[int], populated_fields: set[int]) -> None:
    lines = []
    for field in fields:
        value = [1.0] if field in populated_fields else [0.0]
        stats = {"observation.ee_pose": {"max": value, "min": value}}
        lines.append(json.dumps({"episode_index": field, "stats": stats}))
    (root / "meta" / "episodes_stats.jsonl").write_text("\n".join(lines) + "\n")


@pytest.fixture
def annotation_root(tmp_path):
    _write_dataset(tmp_path, num_episodes=len(_ANNOTATION_EPISODES_BY_FIELD))
    _write_annotated_episodes(tmp_path, _ANNOTATION_EPISODES_BY_FIELD)
    return tmp_path


def test_subtask_annotated_ranks_are_the_episodes_the_target_table_gives_no_episode_role(annotation_root):
    records = [_ANNOTATION_EPISODES_BY_FIELD[field] for field in sorted(_ANNOTATION_EPISODES_BY_FIELD)]
    lengths = np.array([record["length"] for record in records])
    ends = np.cumsum(lengths)
    boundaries = np.stack([ends - lengths, ends], axis=1)
    table = abc_lerobot_dataset.build_subtask_target_table(
        boundaries, [record.get("action_config") for record in records]
    )
    ranks_with_episode_role = {
        rank
        for rank, (start, end) in enumerate(boundaries)
        if np.all(table.roles(int(start), int(end)) == Role.EPISODE)
    }

    ranks = abc_lerobot_dataset.read_subtask_annotated_episode_indices(str(annotation_root))

    assert set(ranks).isdisjoint(ranks_with_episode_role)
    assert set(ranks) | ranks_with_episode_role == set(range(len(records)))
    assert ranks == _ANNOTATED_RANKS


def test_subtask_annotated_ranks_need_the_episode_metadata(tmp_path):
    _write_dataset(tmp_path)
    (tmp_path / "meta" / "episodes.jsonl").unlink()

    with pytest.raises(FileNotFoundError, match=r"subtask-annotated episodes.*episodes\.jsonl"):
        abc_lerobot_dataset.read_subtask_annotated_episode_indices(str(tmp_path))


def test_subtask_annotated_ranks_reject_a_repeated_episode_index(tmp_path):
    _write_dataset(tmp_path)
    record = json.dumps({"episode_index": 3, "length": 10, "action_config": [_segment(0, 5, "Grab")]})
    (tmp_path / "meta" / "episodes.jsonl").write_text(f"{record}\n{record}\n")

    with pytest.raises(ValueError, match=r"episode_index 3 more than once"):
        abc_lerobot_dataset.read_subtask_annotated_episode_indices(str(tmp_path))


def test_discovery_keeps_every_episode_unless_asked_for_the_subtask_annotated_ones(annotation_root):
    (all_episodes,) = _discover_without_timing(str(annotation_root), split="all")
    (annotated_only,) = _discover_without_timing(
        str(annotation_root), split="all", subtask_annotated_episodes_only=True
    )

    assert all_episodes.keep_episode_indices is None
    assert annotated_only.keep_episode_indices == _ANNOTATED_RANKS


def test_subtask_annotated_discovery_intersects_the_split(tmp_path):
    # One unannotated episode cannot empty a split, whose validation side holds two episodes.
    num_episodes = 40
    unannotated_field = 17
    annotated_record = {"length": 10, "action_config": [_segment(0, 5, "Grab")]}
    unannotated_record = {"length": 10, "action_config": None}
    records_by_field = dict.fromkeys(range(num_episodes), annotated_record)
    records_by_field[unannotated_field] = unannotated_record
    _write_dataset(tmp_path, num_episodes=num_episodes)
    _write_annotated_episodes(tmp_path, records_by_field)
    annotated_ranks = set(range(num_episodes)) - {unannotated_field}

    (train_spec,) = _discover_without_timing(str(tmp_path), split="train", subtask_annotated_episodes_only=True)
    (val_spec,) = _discover_without_timing(str(tmp_path), split="val", subtask_annotated_episodes_only=True)

    assert set(train_spec.keep_episode_indices).isdisjoint(val_spec.keep_episode_indices)
    assert set(train_spec.keep_episode_indices) | set(val_spec.keep_episode_indices) == annotated_ranks


def test_subtask_annotated_discovery_intersects_the_ee_pose_filter(annotation_root):
    fields = sorted(_ANNOTATION_EPISODES_BY_FIELD)
    _write_ee_pose_stats(annotation_root, fields, populated_fields={0, 1, 9})

    (spec,) = _discover_without_timing(
        str(annotation_root), split="all", ee_pose_only=True, subtask_annotated_episodes_only=True
    )

    assert spec.keep_episode_indices == (0, 7)


def test_subtask_annotated_discovery_raises_when_no_episode_is_left(tmp_path):
    fields = [0, 1, 2]
    unannotated_record = {"length": 10, "action_config": None}
    annotated_record = {"length": 10, "action_config": [_segment(0, 5, "Grab")]}
    _write_dataset(tmp_path, num_episodes=len(fields))
    _write_annotated_episodes(tmp_path, dict.fromkeys(fields, unannotated_record))
    with pytest.raises(ValueError, match=r"No ABC-130k episodes.*carry subtask annotations\."):
        _discover_without_timing(str(tmp_path), split="all", subtask_annotated_episodes_only=True)

    _write_annotated_episodes(tmp_path, dict.fromkeys(fields, annotated_record))
    _write_ee_pose_stats(tmp_path, fields, populated_fields=set())
    with pytest.raises(ValueError, match=r"carry subtask annotations after the ee_pose filter"):
        _discover_without_timing(str(tmp_path), split="all", ee_pose_only=True, subtask_annotated_episodes_only=True)


def test_data_config_forwards_the_subtask_annotated_episodes_option(annotation_root):
    default_factory = AbcLeRobotDataConfig(discover_root=str(annotation_root), reads_without_episode_timing=True)
    annotated_factory = AbcLeRobotDataConfig(
        discover_root=str(annotation_root), subtask_annotated_episodes_only=True, reads_without_episode_timing=True
    )

    (default_spec,) = default_factory.resolve_datasets()
    (annotated_spec,) = annotated_factory.resolve_datasets()

    assert default_spec.keep_episode_indices is None
    assert annotated_spec.keep_episode_indices == _ANNOTATED_RANKS


def _calibrating_dataset(state_history_lag_seconds: tuple[float, ...]) -> abc_lerobot_dataset.AbcLeRobotDataset:
    dataset = object.__new__(abc_lerobot_dataset.AbcLeRobotDataset)
    dataset._calibrate_mount_from_ee_pose = True
    dataset._calibrates_per_episode = True
    dataset._gripper_type_by_episode = None
    dataset._eef_calibration_by_episode = {}
    dataset._forward_kinematics = object()
    dataset._state_history_lag_seconds = state_history_lag_seconds
    return dataset


def test_mount_calibration_reads_the_current_frame_whether_or_not_state_history_leads_the_window(monkeypatch):
    """An episode first reached mid-episode must get the same alignment with and without history rows."""
    monkeypatch.setattr(
        molmo_yam_lerobot_dataset.yam_kinematics,
        "infer_abc_eef_calibration",
        lambda joints, ee_pose, fk: types.SimpleNamespace(inferred_from_joints=joints.copy(), ee_pose=ee_pose.copy()),
    )
    current = np.arange(14, dtype=np.float32)
    successor = current + 100.0
    history = np.stack([current - 1.0, current - 2.0])
    ee_pose = np.arange(32, dtype=np.float32)

    without_history = _calibrating_dataset(())._calibration_for_frame(
        {"episode_index": 9, "observation.state": np.stack([current, successor]), "observation.ee_pose": ee_pose}, 0
    )
    with_history = _calibrating_dataset((0.1, 0.2))._calibration_for_frame(
        {
            "episode_index": 9,
            "observation.state": np.concatenate([history[::-1], current[None], successor[None]]),
            "observation.ee_pose": ee_pose,
        },
        0,
    )
    bc_with_history = _calibrating_dataset((0.1, 0.2))._calibration_for_frame(
        {
            "episode_index": 9,
            "observation.state": np.concatenate([history[::-1], current[None]]),
            "observation.ee_pose": ee_pose,
        },
        0,
    )
    bc_without_history = _calibrating_dataset(())._calibration_for_frame(
        {"episode_index": 9, "observation.state": current, "observation.ee_pose": ee_pose}, 0
    )

    for calibration in (without_history, with_history, bc_with_history, bc_without_history):
        np.testing.assert_array_equal(calibration.inferred_from_joints, current)
        np.testing.assert_array_equal(calibration.ee_pose, ee_pose)


def test_camera_display_shapes_come_from_each_episodes_station(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()

    def calibration(width, height, topics):
        return {topic: {"width": width, "height": height} for topic in topics}

    entries = [
        {
            "episode_index": 0,
            "camera_intrinsics": calibration(848, 480, ("/top-camera", "/left-wrist-camera", "/right-wrist-camera")),
        },
        # A ZED-X station records its top camera on the stereo-left topic.
        {
            "episode_index": 1,
            "camera_intrinsics": calibration(
                1920, 1200, ("/top-left-camera", "/left-wrist-camera", "/right-wrist-camera")
            ),
        },
        # The left wrist is missing from a few episodes' calibration; it records at its station's size.
        {"episode_index": 3, "camera_intrinsics": calibration(640, 480, ("/top-camera", "/right-wrist-camera"))},
    ]
    (meta / "camera_intrinsics.jsonl").write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")

    shapes = abc_lerobot_dataset.read_camera_display_shapes(str(tmp_path))

    assert shapes.shape("observation.images.top", 0) == (480.0, 848.0)
    assert shapes.shape("observation.images.right", 1) == (1200.0, 1920.0)
    assert shapes.shape("observation.images.top", 1) == (1200.0, 1920.0)
    assert shapes.shape("observation.images.left", 3) == (480.0, 640.0)
    with pytest.raises(KeyError, match="episode 2"):
        shapes.shape("observation.images.left", 2)


def test_camera_display_shapes_reject_a_station_recording_at_two_sizes(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    entry = {
        "episode_index": 0,
        "camera_intrinsics": {
            "/top-camera": {"width": 848, "height": 480},
            "/left-wrist-camera": {"width": 640, "height": 480},
        },
    }
    (meta / "camera_intrinsics.jsonl").write_text(json.dumps(entry) + "\n")

    with pytest.raises(ValueError, match="different sizes"):
        abc_lerobot_dataset.read_camera_display_shapes(str(tmp_path))


# =============================================================================
# Rig tables
# =============================================================================

_RIG_POSITION_COLUMNS = ("right_base_in_left_x", "right_base_in_left_y", "right_base_in_left_z")
_RIG_QUATERNION_COLUMNS = (
    "right_base_in_left_qw",
    "right_base_in_left_qx",
    "right_base_in_left_qy",
    "right_base_in_left_qz",
)
_RIG_GRASP_POINT_COLUMNS = ("tcp_x", "tcp_y", "tcp_z")
_LINEAR_GRASP_POINT = (0.0, 0.0, 0.1347)
_LOGGED_AND_CAMERA_STATUSES = ("VERIFIED_LOGGED_POSE", "VERIFIED_CAMERA")


def _rig_row(
    *,
    status: str = "VERIFIED_LOGGED_POSE",
    right_base_y: float | None = -0.61,
    grasp_point: tuple[float, float, float] | None = _LINEAR_GRASP_POINT,
    gripper_type: str = "linear",
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> dict:
    """One rig-table row. Without a right base or grasp point those columns are NaN, as in the table's UNKNOWN rows."""
    nan = float("nan")
    right_base = (nan, nan, nan) if right_base_y is None else (0.0, right_base_y, 0.0)
    base_quaternion = (nan, nan, nan, nan) if right_base_y is None else quaternion
    grasp = (nan, nan, nan) if grasp_point is None else grasp_point
    return {
        "status": status,
        "gripper_type": gripper_type,
        **dict(zip(_RIG_POSITION_COLUMNS, right_base, strict=True)),
        **dict(zip(_RIG_QUATERNION_COLUMNS, base_quaternion, strict=True)),
        **dict(zip(_RIG_GRASP_POINT_COLUMNS, grasp, strict=True)),
    }


def _unknown_rig_row() -> dict:
    return _rig_row(status="UNKNOWN", right_base_y=None, grasp_point=None, gripper_type="unknown")


def _write_rig_table(path, rows: list[tuple[int, dict]], *, index_name: str | None = "episode_index") -> str:
    """Write a rig table indexed by raw episode_index, as the audit's table is; an index name of None omits it."""
    index = pd.Index([episode_index for episode_index, _ in rows], name=index_name)
    pd.DataFrame([row for _, row in rows], index=index).to_parquet(path)
    return str(path)


def _write_gappy_dataset(root, field_indices) -> None:
    _write_dataset(root, lengths_by_field=dict.fromkeys(field_indices, 10))


def test_rig_table_discovery_keeps_the_ranks_of_the_admitted_raw_episode_ids_of_a_gappy_dataset(tmp_path, caplog):
    # Raw ids 0, 1, 3, 4 and 7 sit at ranks 0 to 4 (the episodes file lists them out of order). The table also has rows
    # for ids 2 and 5, which the dataset lacks.
    _write_gappy_dataset(tmp_path, [7, 0, 4, 1, 3])
    table_path = _write_rig_table(
        tmp_path / "rig.parquet",
        [
            (0, _rig_row()),
            (1, _unknown_rig_row()),
            (2, _rig_row()),
            (3, _rig_row(status="VERIFIED_CAMERA", right_base_y=-0.8)),
            (4, _rig_row(status="INFERRED_CAMERA_LOWCONF")),
            (5, _rig_row()),
            (7, _rig_row()),
        ],
    )
    caplog.set_level(logging.INFO)

    (spec,) = _discover_without_timing(
        str(tmp_path), rig_table_path=table_path, rig_table_statuses=_LOGGED_AND_CAMERA_STATUSES
    )

    assert spec.keep_episode_indices == (0, 2, 4)
    assert "admits 3 of the 5 episodes" in caplog.text
    assert "'status UNKNOWN is not admitted': 1" in caplog.text
    assert "'status INFERRED_CAMERA_LOWCONF is not admitted': 1" in caplog.text
    assert "2 table rows are for episodes the dataset lacks" in caplog.text


def test_rig_table_discovery_intersects_the_other_filters(tmp_path):
    _write_gappy_dataset(tmp_path, [0, 1, 2, 3])
    table_path = _write_rig_table(
        tmp_path / "rig.parquet",
        [(0, _rig_row()), (1, _rig_row()), (2, _unknown_rig_row()), (3, _rig_row())],
    )
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps([1, 2, 3]))

    (spec,) = _discover_without_timing(
        str(tmp_path),
        rig_table_path=table_path,
        rig_table_statuses=("VERIFIED_LOGGED_POSE",),
        episode_allowlist_path=str(allowlist),
    )

    assert spec.keep_episode_indices == (1, 3)


def test_rig_table_discovery_raises_when_a_dataset_episode_has_no_row(tmp_path):
    _write_gappy_dataset(tmp_path, [0, 3, 6])
    table_path = _write_rig_table(tmp_path / "rig.parquet", [(0, _rig_row()), (3, _rig_row())])

    with pytest.raises(ValueError, match=r"no row for 1 of the 3 episodes.*episode_index 6"):
        _discover_without_timing(str(tmp_path), rig_table_path=table_path, rig_table_statuses=("VERIFIED_LOGGED_POSE",))


def test_rig_table_discovery_raises_when_the_table_repeats_an_episode(tmp_path):
    _write_gappy_dataset(tmp_path, [0, 3])
    table_path = _write_rig_table(
        tmp_path / "rig.parquet", [(0, _rig_row()), (3, _rig_row()), (3, _rig_row(right_base_y=-0.8))]
    )

    with pytest.raises(ValueError, match=r"repeating an earlier episode_index \(first: 3\)"):
        _discover_without_timing(str(tmp_path), rig_table_path=table_path, rig_table_statuses=("VERIFIED_LOGGED_POSE",))


def test_rig_table_discovery_raises_when_the_table_admits_none_of_the_kept_episodes(tmp_path):
    _write_gappy_dataset(tmp_path, [0, 1])
    table_path = _write_rig_table(
        tmp_path / "rig.parquet", [(0, _unknown_rig_row()), (1, _unknown_rig_row()), (5, _rig_row())]
    )

    with pytest.raises(ValueError, match="admits none of the ABC-130k episodes"):
        _discover_without_timing(str(tmp_path), rig_table_path=table_path, rig_table_statuses=("VERIFIED_LOGGED_POSE",))


def test_rig_table_statuses_need_a_rig_table_in_discovery(tmp_path):
    _write_dataset(tmp_path)

    with pytest.raises(ValueError, match="rig_table_statuses requires rig_table_path"):
        _discover_without_timing(str(tmp_path), rig_table_statuses=("VERIFIED_CAMERA",))


def test_a_rig_table_admits_only_listed_statuses_whose_rows_carry_a_rig_and_a_grasp_point(tmp_path):
    table_path = _write_rig_table(
        tmp_path / "rig.parquet",
        [
            (0, _rig_row()),
            (1, _rig_row(status="INFERRED_CAMERA_LOWCONF", right_base_y=None, grasp_point=None)),
            (2, _rig_row(status="VERIFIED_CAMERA", gripper_type="unknown", grasp_point=None)),
            (3, _unknown_rig_row()),
        ],
    )

    table = molmo_yam_lerobot_dataset.read_episode_calibration_table(
        table_path, ("VERIFIED_LOGGED_POSE", "VERIFIED_CAMERA", "INFERRED_CAMERA_LOWCONF")
    )

    assert table.episode_indices.tolist() == [0]
    assert dict(table.not_admitted_reasons) == {
        1: "status INFERRED_CAMERA_LOWCONF has no rig value",
        2: "gripper type unknown has no grasp point",
        3: "status UNKNOWN is not admitted",
    }


def test_a_rig_table_status_that_matches_no_row_raises(tmp_path):
    table_path = _write_rig_table(tmp_path / "rig.parquet", [(0, _rig_row())])

    with pytest.raises(ValueError, match="no row with status"):
        molmo_yam_lerobot_dataset.read_episode_calibration_table(
            table_path, ("VERIFIED_LOGGED_POSE", "VERIFIED_CAMERA_TRANSFER")
        )


def test_a_rig_table_needs_a_status_to_admit(tmp_path):
    table_path = _write_rig_table(tmp_path / "rig.parquet", [(0, _rig_row())])

    with pytest.raises(ValueError, match="at least one status"):
        molmo_yam_lerobot_dataset.read_episode_calibration_table(table_path, ())


def test_a_rig_table_must_be_indexed_by_episode_index(tmp_path):
    table_path = _write_rig_table(tmp_path / "rig.parquet", [(0, _rig_row())], index_name=None)

    with pytest.raises(ValueError, match="must be indexed by the integer episode_index"):
        molmo_yam_lerobot_dataset.read_episode_calibration_table(table_path, ("VERIFIED_LOGGED_POSE",))


def test_a_rig_table_admitting_a_rotated_right_base_raises(tmp_path):
    table_path = _write_rig_table(
        tmp_path / "rig.parquet", [(0, _rig_row()), (4, _rig_row(quaternion=(0.0, 0.0, 0.0, 1.0)))]
    )

    with pytest.raises(ValueError, match=r"rotate the right base.*first: episode 4"):
        molmo_yam_lerobot_dataset.read_episode_calibration_table(table_path, ("VERIFIED_LOGGED_POSE",))


def test_a_sign_flipped_identity_quaternion_is_no_rotation(tmp_path):
    table_path = _write_rig_table(tmp_path / "rig.parquet", [(0, _rig_row(quaternion=(-1.0, 0.0, 0.0, 0.0)))])

    table = molmo_yam_lerobot_dataset.read_episode_calibration_table(table_path, ("VERIFIED_LOGGED_POSE",))

    assert table.episode_indices.tolist() == [0]


def test_the_loader_requires_the_rig_table_to_admit_every_kept_episode(tmp_path):
    _write_gappy_dataset(tmp_path, [0, 3, 6])
    table_path = _write_rig_table(tmp_path / "rig.parquet", [(0, _rig_row()), (3, _unknown_rig_row()), (6, _rig_row())])
    table = molmo_yam_lerobot_dataset.read_episode_calibration_table(table_path, ("VERIFIED_LOGGED_POSE",))

    def spec(keep_episode_indices):
        return lerobot_rl_dataset.LeRobotDatasetSpec(
            name="abc_130k",
            repo_id="abc_130k",
            weight=1.0,
            root=str(tmp_path),
            keep_episode_indices=keep_episode_indices,
        )

    molmo_yam_lerobot_dataset._require_kept_episodes_in_rig_table(spec((0, 2)), table)
    with pytest.raises(ValueError, match=r"1 of the 3 episodes.*first: episode 3, status UNKNOWN is not admitted"):
        molmo_yam_lerobot_dataset._require_kept_episodes_in_rig_table(spec(None), table)


def _stub_spec() -> lerobot_rl_dataset.LeRobotDatasetSpec:
    return lerobot_rl_dataset.LeRobotDatasetSpec(name="abc_130k", repo_id="abc_130k", weight=1.0)


@pytest.mark.parametrize(
    ("datasets", "loader_kwargs", "message"),
    [
        ([_stub_spec()], {"episode_calibration_table_path": "rig.parquet"}, "requires apply_forward_kinematics"),
        (
            [_stub_spec()],
            {
                "episode_calibration_table_path": "rig.parquet",
                "apply_forward_kinematics": True,
                "calibrate_mount_from_ee_pose": True,
            },
            "choose one",
        ),
        (
            [_stub_spec(), _stub_spec()],
            {"episode_calibration_table_path": "rig.parquet", "apply_forward_kinematics": True},
            "keyed by one dataset",
        ),
        (
            [_stub_spec()],
            {"episode_calibration_table_statuses": ("VERIFIED_CAMERA",), "apply_forward_kinematics": True},
            "requires episode_calibration_table_path",
        ),
    ],
    ids=["no_forward_kinematics", "ee_pose_mount", "two_datasets", "statuses_without_table"],
)
def test_the_loader_rejects_a_rig_table_it_cannot_apply(datasets, loader_kwargs, message):
    with pytest.raises(ValueError, match=message):
        abc_lerobot_dataset.AbcLeRobotDataset(datasets, action_chunk_size=1, **loader_kwargs)


_JOINTS = np.array(
    [0.17, 1.11, 0.82, -0.63, 0.31, -0.22, 0.42, -0.08, 1.24, 0.91, -0.47, -0.28, 0.19, 0.73], dtype=np.float32
)
_EPISODE_7_RIG = yam_kinematics.YamEefCalibration(
    right_base_position=np.array([0.0, -0.61, 0.0]), grasp_point_in_flange=np.array(_LINEAR_GRASP_POINT)
)
# Episode 12's table grasp point is no stock gripper's, so it can only reach forward kinematics from the table.
_EPISODE_12_RIG = yam_kinematics.YamEefCalibration(
    right_base_position=np.array([0.0, -0.8, 0.0]), grasp_point_in_flange=np.array([0.0, 0.0, 0.15])
)


def _table_calibrated_dataset(tmp_path, *, state_history_lag_seconds=()) -> abc_lerobot_dataset.AbcLeRobotDataset:
    """A loader that takes episodes 7 (linear gripper, 0.61 m rig) and 12 (labeled crank, 0.80 m rig) from a table."""
    table_path = _write_rig_table(
        tmp_path / "rig.parquet",
        [
            (7, _rig_row(right_base_y=-0.61)),
            (
                12,
                _rig_row(
                    status="VERIFIED_CAMERA", right_base_y=-0.8, grasp_point=(0.0, 0.0, 0.15), gripper_type="crank"
                ),
            ),
            (30, _unknown_rig_row()),
        ],
    )
    dataset = object.__new__(abc_lerobot_dataset.AbcLeRobotDataset)
    dataset._apply_forward_kinematics = True
    dataset._forward_kinematics = yam_kinematics.YamForwardKinematics()
    dataset._calibrate_mount_from_ee_pose = False
    dataset._gripper_type_by_episode = {7: "linear", 12: "crank"}
    dataset._episode_calibration_table = molmo_yam_lerobot_dataset.read_episode_calibration_table(
        table_path, _LOGGED_AND_CAMERA_STATUSES
    )
    dataset._calibrates_per_episode = True
    dataset._eef_calibration_by_episode = {}
    dataset._state_history_lag_seconds = state_history_lag_seconds
    dataset._action_history_steps = 0
    return dataset


def test_each_episode_is_calibrated_from_its_own_rig_table_row_whatever_its_gripper_type_label(tmp_path):
    dataset = _table_calibrated_dataset(tmp_path)

    first = dataset._calibration_for_frame({"episode_index": 7, "observation.state": _JOINTS}, ds_idx=0)
    second = dataset._calibration_for_frame({"episode_index": 12, "observation.state": _JOINTS}, ds_idx=0)

    np.testing.assert_array_equal(first.right_base_position, _EPISODE_7_RIG.right_base_position)
    np.testing.assert_array_equal(second.right_base_position, _EPISODE_12_RIG.right_base_position)
    np.testing.assert_array_equal(first.grasp_point_in_flange, _EPISODE_7_RIG.grasp_point_in_flange)
    np.testing.assert_array_equal(second.grasp_point_in_flange, _EPISODE_12_RIG.grasp_point_in_flange)
    assert dataset._gripper_type_by_episode[12] == "crank"
    assert not np.array_equal(second.grasp_point_in_flange, yam_kinematics.YAM_GRASP_POINT_IN_FLANGE["crank"])
    assert dataset._calibration_for_frame({"episode_index": 7, "observation.state": _JOINTS}, ds_idx=0) is first


@pytest.mark.parametrize(("episode_index", "rig"), [(7, _EPISODE_7_RIG), (12, _EPISODE_12_RIG)])
def test_the_table_rig_reaches_forward_kinematics_for_the_current_frame_and_its_history_rows(
    tmp_path, episode_index, rig
):
    dataset = _table_calibrated_dataset(tmp_path, state_history_lag_seconds=(0.1, 0.2))
    # Two history rows, the current frame, then its successor, read from an episode never assembled before.
    window = np.stack([_JOINTS - 0.1, _JOINTS - 0.05, _JOINTS, _JOINTS + 0.05])

    calibration = dataset._calibration_for_frame({"episode_index": episode_index, "observation.state": window}, 0)
    projected = dataset._project_joints(window, calibration)

    for row in range(window.shape[0]):
        np.testing.assert_allclose(
            projected[row],
            yam_kinematics.joints_to_bimanual_eef(window[row], dataset._forward_kinematics, rig),
            atol=1e-5,
        )


def test_the_two_episodes_rigs_project_the_same_joints_differently(tmp_path):
    dataset = _table_calibrated_dataset(tmp_path)

    projections = [
        dataset._project_joints(
            _JOINTS, dataset._calibration_for_frame({"episode_index": episode, "observation.state": _JOINTS}, 0)
        )
        for episode in (7, 12)
    ]

    right_arm_position = slice(8, 11)
    assert not np.allclose(projections[0][right_arm_position], projections[1][right_arm_position], atol=1e-2)


def test_an_episode_the_rig_table_does_not_admit_raises_when_its_frame_is_assembled(tmp_path):
    dataset = _table_calibrated_dataset(tmp_path)

    with pytest.raises(ValueError, match=r"Episode 30 has no admitted rig.*status UNKNOWN is not admitted"):
        dataset._calibration_for_frame({"episode_index": 30, "observation.state": _JOINTS}, ds_idx=0)
    with pytest.raises(ValueError, match=r"Episode 99 has no admitted rig.*it has no row"):
        dataset._calibration_for_frame({"episode_index": 99, "observation.state": _JOINTS}, ds_idx=0)


def test_norm_stats_project_whole_episodes_with_the_rig_table_row(tmp_path):
    dataset = _table_calibrated_dataset(tmp_path)
    states = np.stack([_JOINTS, _JOINTS + 0.1])
    actions = states + 0.05

    state, action = dataset._convert_episode(
        {"observation.state": states, "action": actions, "episode_index": np.array([12, 12])}, ds_idx=0
    )

    for projected, joints in ((state, states), (action, actions)):
        np.testing.assert_allclose(
            projected,
            yam_kinematics.joints_to_bimanual_eef(joints, dataset._forward_kinematics, _EPISODE_12_RIG),
            atol=1e-5,
        )
    assert dataset._norm_stats_extra_columns() == ("episode_index",)


def test_the_rig_table_and_the_gripper_type_labels_must_agree_where_both_exist(tmp_path):
    table = _table_calibrated_dataset(tmp_path)._episode_calibration_table

    table.require_matching_gripper_types({7: "linear", 12: "crank", 99: "crank"})
    table.require_matching_gripper_types({})
    with pytest.raises(ValueError, match=r"1 of the 2 episodes admitted by.*first: episode 12"):
        table.require_matching_gripper_types({7: "linear", 12: "linear"})


def test_data_config_forwards_the_rig_table_to_discovery(tmp_path):
    _write_gappy_dataset(tmp_path, [0, 1, 3, 4, 5])
    table_path = _write_rig_table(
        tmp_path / "rig.parquet",
        [
            (0, _rig_row()),
            (1, _rig_row(status="VERIFIED_CAMERA")),
            (3, _rig_row(status="VERIFIED_CAMERA_TRANSFER")),
            (4, _rig_row(status="INFERRED_CAMERA_LOWCONF")),
            (5, _unknown_rig_row()),
        ],
    )
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path),
        apply_forward_kinematics=True,
        rig_table_path=table_path,
        rig_table_statuses=ABC_RIG_TABLE_VALUE_STATUSES,
        reads_without_episode_timing=True,
    )

    (spec,) = factory.resolve_datasets()

    assert spec.keep_episode_indices == (0, 1, 2, 3)


def test_a_rig_table_is_a_way_to_choose_abcs_rig_calibration_without_ee_pose_only(tmp_path):
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path),
        apply_forward_kinematics=True,
        rig_table_path=str(tmp_path / "rig.parquet"),
        rig_table_statuses=ABC_RIG_TABLE_VALUE_STATUSES,
    )

    assert not factory.ee_pose_only
    assert not factory.subtask_prompts


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"ee_pose_only": True}, "ee_pose_only"),
        ({"apply_forward_kinematics": False}, "requires apply_forward_kinematics"),
        ({"rig_table_statuses": ()}, "requires rig_table_statuses"),
        ({"rig_table_statuses": ("VERIFIED_CAMERA", "VERIFIED_CAMERA")}, "lists a status twice"),
    ],
    ids=["ee_pose_only", "no_forward_kinematics", "no_statuses", "repeated_status"],
)
def test_a_rig_table_rejects_the_settings_it_cannot_combine_with(tmp_path, fields, message):
    config_fields = {
        "discover_root": str(tmp_path),
        "apply_forward_kinematics": True,
        "rig_table_path": str(tmp_path / "rig.parquet"),
        "rig_table_statuses": ("VERIFIED_CAMERA",),
        **fields,
    }

    with pytest.raises(ValueError, match=message):
        AbcLeRobotDataConfig(**config_fields)


def test_rig_table_statuses_need_a_rig_table_in_the_config(tmp_path):
    with pytest.raises(ValueError, match="rig_table_statuses requires rig_table_path"):
        AbcLeRobotDataConfig(discover_root=str(tmp_path), rig_table_statuses=("VERIFIED_CAMERA",))


def test_discovery_reads_steady_60_hz_episodes_at_their_rate_in_their_own_spec(tmp_path):
    sidecar = _write_measured_dataset(
        tmp_path,
        {
            0: _steady_30_hz_timestamps(300),
            1: np.arange(300) / 60,
            2: _gap_timestamps(300),
            3: _steady_30_hz_timestamps(200),
        },
    )

    with pytest.raises(ValueError, match="needs exclude_mistimed_episodes"):
        abc_lerobot_dataset.discover_abc_specs(
            str(tmp_path), split="all", read_double_rate_episodes=True, episode_timing_path=sidecar
        )
    thirty_hz, sixty_hz = abc_lerobot_dataset.discover_abc_specs(
        str(tmp_path),
        split="all",
        composite_videos=False,
        exclude_mistimed_episodes=True,
        read_double_rate_episodes=True,
        episode_timing_path=sidecar,
    )

    # The episode with a long gap fits neither rate and is left out.
    assert (thirty_hz.keep_episode_indices, thirty_hz.row_rate_hz) == ((0, 3), None)
    assert (sixty_hz.keep_episode_indices, sixty_hz.row_rate_hz) == ((1,), 60.0)
    assert sixty_hz.repo_id == thirty_hz.repo_id
    assert AbcLeRobotDataConfig(datasets=(thirty_hz, sixty_hz), episode_timing_path=sidecar).resolve_datasets() == (
        thirty_hz,
        sixty_hz,
    )


def test_data_config_refuses_explicit_specs_keeping_ranks_beyond_the_dataset(tmp_path):
    sidecar = _write_dataset(tmp_path, num_episodes=3)
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k", repo_id="abc_130k", weight=1.0, root=str(tmp_path), keep_episode_indices=(0, 3)
    )

    with pytest.raises(ValueError, match="fall outside the 3 episodes"):
        AbcLeRobotDataConfig(datasets=(spec,), episode_timing_path=sidecar).resolve_datasets()


def test_double_rate_episodes_need_per_camera_videos_even_when_none_is_kept(tmp_path):
    sidecar = _write_measured_dataset(tmp_path, {0: _steady_30_hz_timestamps(300)})

    with pytest.raises(ValueError, match="need per-camera videos"):
        abc_lerobot_dataset.discover_abc_specs(
            str(tmp_path),
            split="all",
            exclude_mistimed_episodes=True,
            read_double_rate_episodes=True,
            episode_timing_path=sidecar,
        )


@pytest.mark.parametrize(
    ("spec_fields", "error"),
    [
        ({"keep_episode_indices": (0, 1)}, "were not recorded steadily"),
        ({"keep_episode_indices": (1,), "row_rate_hz": 45.0}, "not 45 Hz"),
        ({"keep_episode_indices": (1,), "composite_videos_dir": "/videos"}, "needs per-camera videos"),
        ({"root": None}, "has no root"),
    ],
    ids=["keeps_a_30_hz_episode", "wrong_rate", "composite_videos", "no_root"],
)
def test_data_config_refuses_explicit_double_rate_specs_discovery_would_not_make(tmp_path, spec_fields, error):
    sidecar = _write_measured_dataset(tmp_path, {0: _steady_30_hz_timestamps(300), 1: np.arange(300) / 60})
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(
        name="abc_130k_double_rate", repo_id="abc_130k", weight=1.0, root=str(tmp_path), row_rate_hz=60.0
    )

    with pytest.raises(ValueError, match=error):
        AbcLeRobotDataConfig(
            datasets=(dataclasses.replace(spec, **spec_fields),), episode_timing_path=sidecar
        ).resolve_datasets()


def test_a_config_reading_without_the_timing_sidecar_resolves_without_checking_episode_timing(tmp_path):
    _write_dataset(tmp_path)
    factory = AbcLeRobotDataConfig(discover_root=str(tmp_path), reads_without_episode_timing=True)

    (spec,) = factory.resolve_datasets()

    assert spec.row_rate_hz is None


@pytest.mark.parametrize("excluding_field", ["exclude_mistimed_episodes", "exclude_bursty_timing"])
def test_reading_without_the_timing_sidecar_cannot_exclude_episodes_by_their_timing(tmp_path, excluding_field):
    _write_dataset(tmp_path)
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path), reads_without_episode_timing=True, **{excluding_field: True}
    )

    with pytest.raises(ValueError, match="requires episode_timing_path"):
        factory.resolve_datasets()


def test_reading_without_the_timing_sidecar_contradicts_a_timing_path(tmp_path):
    sidecar = _write_dataset(tmp_path)
    factory = AbcLeRobotDataConfig(
        discover_root=str(tmp_path), episode_timing_path=sidecar, reads_without_episode_timing=True
    )

    with pytest.raises(ValueError, match="contradicts episode_timing_path"):
        factory.resolve_datasets()


def test_explicit_specs_are_not_checked_for_timing_when_the_config_reads_without_the_sidecar(tmp_path):
    spec = lerobot_rl_dataset.LeRobotDatasetSpec(name="abc_130k", repo_id="abc_130k", weight=1.0, root=str(tmp_path))

    assert AbcLeRobotDataConfig(datasets=(spec,), reads_without_episode_timing=True).resolve_datasets() == (spec,)
    with pytest.raises(ValueError, match="needs episode_timing_path"):
        AbcLeRobotDataConfig(datasets=(spec,)).resolve_datasets()
