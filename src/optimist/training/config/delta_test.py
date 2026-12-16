import dataclasses

import pytest

from optimist.training.config.delta import override


@dataclasses.dataclass(frozen=True)
class _Head:
    num_bins: int = 51


@dataclasses.dataclass(frozen=True)
class _SubSpec:
    weight: float = 0.5
    head: _Head = dataclasses.field(default_factory=_Head)


@dataclasses.dataclass(frozen=True)
class _Config:
    name: str = "base"
    batch_size: int = 32
    head: _Head = dataclasses.field(default_factory=_Head)
    sub_specs: tuple[_SubSpec, ...] = (_SubSpec(weight=0.25), _SubSpec(weight=0.75))


def test_override_top_level_field():
    derived = override(_Config(), name="derived", batch_size=64)
    assert derived.name == "derived"
    assert derived.batch_size == 64


def test_override_nested_dataclass_path():
    derived = override(_Config(), name="derived", **{"head.num_bins": 101})
    assert derived.head.num_bins == 101


def test_override_tuple_index_path():
    derived = override(_Config(), name="derived", **{"sub_specs.1.head.num_bins": 11})
    assert derived.sub_specs[0].head.num_bins == 51
    assert derived.sub_specs[1].head.num_bins == 11
    assert isinstance(derived.sub_specs, tuple)


def test_override_does_not_mutate_base():
    base = _Config()
    override(base, name="derived", **{"head.num_bins": 101, "sub_specs.0.weight": 0.9})
    assert base.head.num_bins == 51
    assert base.sub_specs[0].weight == 0.25


def test_override_unknown_field_raises():
    with pytest.raises(AttributeError):
        override(_Config(), name="derived", **{"head.nonexistent_field": 1})


def test_override_out_of_range_index_raises():
    with pytest.raises(IndexError):
        override(_Config(), name="derived", **{"sub_specs.5.weight": 0.1})


def test_override_index_into_non_tuple_raises():
    with pytest.raises(AttributeError):
        override(_Config(), name="derived", **{"batch_size.0": 1})


def test_override_conflicting_paths_raise():
    with pytest.raises(ValueError, match="conflicts"):
        override(_Config(), name="derived", **{"head": _Head(num_bins=3), "head.num_bins": 5})
