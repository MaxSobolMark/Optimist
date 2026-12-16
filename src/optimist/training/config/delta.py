"""Derive configs as deltas of other configs.

`override` is the mechanism for expressing "config B is config A with these field
changes" without re-spelling the whole config. Because all registered configs are
constructed at module import time, an invalid override path fails immediately on
import rather than at training time. `iter_config_field_diffs` is the read-side twin:
given two configs built from the same base (typically via `override`), it recovers
the field paths where they actually differ, so a test can assert a twin's divergence
set directly instead of re-pasting the override call.
"""

from collections.abc import Iterator
import dataclasses
from typing import Any


class _Leaf:
    """Wraps an explicitly-set value so dict-valued overrides aren't mistaken for nested paths."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _apply(obj: Any, tree: dict[str, Any]) -> Any:
    """Recursively rebuild `obj` (a dataclass or tuple) with the leaf overrides in `tree` applied."""
    if isinstance(obj, tuple):
        items = list(obj)
        for key, subtree in tree.items():
            index = int(key)
            items[index] = subtree.value if isinstance(subtree, _Leaf) else _apply(items[index], subtree)
        return tuple(items)
    updates = {}
    for key, subtree in tree.items():
        current = getattr(obj, key)  # AttributeError on bad path — fails at import time
        updates[key] = subtree.value if isinstance(subtree, _Leaf) else _apply(current, subtree)
    return dataclasses.replace(obj, **updates)


def override(base: Any, *, name: str, **overrides: Any) -> Any:
    """Return a copy of `base` renamed to `name` with dotted-path field overrides applied.

    Path segments are dataclass field names; an all-digit segment indexes into a tuple.
    Paths containing dots must be passed via `**{...}`:

    ```
    override(
        base_config,
        name="ltx_robocoin_2s_8hz",
        **{
            "model.pred_num_frames": 16,
            "data.sub_datasets.0.factory.pixel_height": 448,
        },
    )
    ```

    All overrides under a given dataclass node are applied in a single
    `dataclasses.replace`, so `__post_init__` validation sees the fully-updated
    node (mirroring hand-written construction) rather than running once per field.

    Raises AttributeError on an unknown field, IndexError on an out-of-range tuple
    index, and ValueError when two override paths conflict (one a prefix of the other).
    """
    tree: dict[str, Any] = {"name": _Leaf(name)}
    for path, value in overrides.items():
        node = tree
        parts = path.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if isinstance(node, _Leaf):
                raise ValueError(f"Override path '{path}' conflicts with an override of its prefix.")
        if parts[-1] in node:
            raise ValueError(f"Override path '{path}' conflicts with another override path.")
        node[parts[-1]] = _Leaf(value)
    return _apply(base, tree)


def iter_config_field_diffs(base: Any, twin: Any, path: str = "") -> Iterator[tuple[str, Any, Any]]:
    """Yield ``(field_path, base_value, twin_value)`` for every scalar leaf where `base`/`twin` differ.

    Recurses through frozen dataclasses and same-length tuples/lists in lockstep — the same node
    shapes `override` walks — spelling dataclass fields as `.field` and tuple indices as `[i]`
    (`".mot_config.experts[0].num_layers"`, not `".mot_config.experts.0.num_layers"`). A
    leaf appears as one diff rather than per-field diffs whenever its type differs between `base`
    and `twin` (e.g. two different `WeightLoader` subclasses), or whenever a tuple's length
    changes — both stop the recursion and compare the whole node by `!=` instead.
    """
    if dataclasses.is_dataclass(base) and dataclasses.is_dataclass(twin) and type(base) is type(twin):
        for field in dataclasses.fields(base):
            yield from iter_config_field_diffs(
                getattr(base, field.name), getattr(twin, field.name), f"{path}.{field.name}"
            )
    elif isinstance(base, tuple | list) and isinstance(twin, tuple | list) and len(base) == len(twin):
        for index, (base_item, twin_item) in enumerate(zip(base, twin, strict=True)):
            yield from iter_config_field_diffs(base_item, twin_item, f"{path}[{index}]")
    elif base != twin:
        yield path, base, twin
