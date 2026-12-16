"""Shared mmap backing for large LeRobot per-frame precomputations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import errno
import glob
import os
import tempfile
from typing import Any, BinaryIO, NamedTuple
import uuid
import weakref

import numpy as np

import optimist_core.array_typing as at

_FILE_PREFIX = "optimist_shared_arrays_"


def _default_directory() -> str:
    return "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()


def _remove_stale_files(directory: str) -> None:
    """Delete backing files whose creating process is no longer alive."""
    for path in glob.glob(os.path.join(directory, f"{_FILE_PREFIX}*.bin")):
        pid_segment = os.path.basename(path)[len(_FILE_PREFIX) :].split("_")[0]
        if not pid_segment.isdigit():
            continue
        try:
            os.kill(int(pid_segment), 0)
        except ProcessLookupError:
            _unlink_ignoring_missing(path)
        except PermissionError:
            continue


def _unlink_ignoring_missing(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


class _ArrayEntry(NamedTuple):
    offset: int
    shape: tuple[int, ...]
    dtype: str


@dataclasses.dataclass
class _Store:
    path: str
    dataset_wide_array_entries: dict[str, _ArrayEntry]
    numeric_entries: dict[str, list[_ArrayEntry | None]]
    prompt_tables: dict[str, list[tuple[str, ...]]]
    prompt_index_entries: dict[str, list[_ArrayEntry]]


class _DedupedPromptList:
    """Read-only per-frame prompts represented by a string table and shared indices."""

    def __init__(self, unique_prompts: Sequence[str], prompt_indices: at.Int[np.ndarray, " frames"]):
        self._unique_prompts = tuple(unique_prompts)
        self._prompt_indices = prompt_indices

    def __getitem__(self, index: int) -> str:
        return self._unique_prompts[int(self._prompt_indices[index])]

    def __len__(self) -> int:
        return int(self._prompt_indices.shape[0])

    def __iter__(self) -> Iterator[str]:
        return (self._unique_prompts[index] for index in self._prompt_indices)


def _append_array(file: BinaryIO, array: at.Num[np.ndarray, "*dimensions"]) -> _ArrayEntry:
    array = np.ascontiguousarray(array)
    file.write(b"\x00" * ((-file.tell()) % 64))
    offset = file.tell()
    if array.nbytes:
        file.write(memoryview(array).cast("B"))
    return _ArrayEntry(offset=offset, shape=tuple(array.shape), dtype=str(array.dtype))


def _view_array(buffer: at.UInt8[np.memmap, " bytes"] | None, entry: _ArrayEntry) -> at.Num[np.ndarray, "*dimensions"]:
    element_count = int(np.prod(entry.shape, dtype=np.int64))
    if element_count == 0:
        empty = np.empty(entry.shape, dtype=np.dtype(entry.dtype))
        empty.flags.writeable = False
        return empty
    assert buffer is not None
    flat = np.frombuffer(buffer, dtype=np.dtype(entry.dtype), count=element_count, offset=entry.offset)
    return flat.reshape(entry.shape)


@dataclasses.dataclass
class SharedArrayBacking:
    """Own the mmap descriptor and lifecycle for a dataset's shared arrays."""

    directory: str | None = None
    minimum_free_bytes: int = 0
    persistent_path: str | None = None
    store: _Store | None = None

    def __post_init__(self) -> None:
        if self.directory is not None and not self.directory:
            raise ValueError("shared_array_directory must be non-empty when set.")
        if type(self.minimum_free_bytes) is not int or self.minimum_free_bytes < 0:
            raise ValueError("shared_array_minimum_free_bytes must be a non-negative integer.")

    @property
    def path(self) -> str | None:
        return None if self.store is None else self.store.path

    def set_persistent_path(self, path: str) -> None:
        if self.store is not None:
            raise RuntimeError("Persistent shared-array path must be set before the dataset is pickled.")
        if not path:
            raise ValueError("Persistent shared-array path must be non-empty.")
        self.persistent_path = os.path.abspath(os.path.expanduser(path))

    def materialize(
        self,
        owner: Any,
        *,
        dataset_wide_attrs: Sequence[str],
        numeric_attrs: Sequence[str],
        prompt_attrs: Sequence[str],
    ) -> int:
        """Write the configured owner attributes once and replace them with mmap views."""
        if self.store is not None:
            return os.path.getsize(self.store.path)

        backing_directory = (
            os.path.dirname(self.persistent_path)
            if self.persistent_path is not None
            else os.path.expanduser(self.directory or _default_directory())
        )
        os.makedirs(backing_directory, exist_ok=True)
        _remove_stale_files(backing_directory)
        backing_path = self.persistent_path or os.path.join(
            backing_directory,
            f"{_FILE_PREFIX}{os.getpid()}_{uuid.uuid4().hex}.bin",
        )
        staging_path = backing_path if self.persistent_path is None else f"{backing_path}.{uuid.uuid4().hex}.partial"

        prompt_tables: dict[str, list[tuple[str, ...]]] = {}
        prompt_index_arrays: dict[str, list[np.ndarray]] = {}
        for attr in prompt_attrs:
            tables = []
            index_arrays = []
            for prompts in getattr(owner, attr):
                unique_prompts: list[str] = []
                prompt_to_index: dict[str, int] = {}
                prompt_indices = np.empty(len(prompts), dtype=np.int32)
                for frame_index, prompt in enumerate(prompts):
                    if prompt not in prompt_to_index:
                        prompt_to_index[prompt] = len(unique_prompts)
                        unique_prompts.append(prompt)
                    prompt_indices[frame_index] = prompt_to_index[prompt]
                tables.append(tuple(unique_prompts))
                index_arrays.append(prompt_indices)
            prompt_tables[attr] = tables
            prompt_index_arrays[attr] = index_arrays

        arrays = [getattr(owner, attr) for attr in dataset_wide_attrs]
        arrays.extend(array for attr in numeric_attrs for array in getattr(owner, attr) if array is not None)
        arrays.extend(array for index_arrays in prompt_index_arrays.values() for array in index_arrays)
        planned_bytes = 0
        for array in arrays:
            planned_bytes += (-planned_bytes) % 64 + np.asarray(array).nbytes
        self._require_free_space(backing_directory, planned_bytes)

        dataset_wide_entries: dict[str, _ArrayEntry] = {}
        numeric_entries: dict[str, list[_ArrayEntry | None]] = {}
        prompt_index_entries: dict[str, list[_ArrayEntry]] = {}
        try:
            with open(staging_path, "xb") as file:
                for attr in dataset_wide_attrs:
                    dataset_wide_entries[attr] = _append_array(file, getattr(owner, attr))
                for attr in numeric_attrs:
                    numeric_entries[attr] = [
                        None if array is None else _append_array(file, array) for array in getattr(owner, attr)
                    ]
                for attr, index_arrays in prompt_index_arrays.items():
                    prompt_index_entries[attr] = [_append_array(file, array) for array in index_arrays]
                total_bytes = file.tell()
            self._require_free_space(backing_directory, 0)
            if self.persistent_path is not None:
                os.replace(staging_path, backing_path)
        except BaseException:
            _unlink_ignoring_missing(staging_path)
            raise

        self.store = _Store(
            path=backing_path,
            dataset_wide_array_entries=dataset_wide_entries,
            numeric_entries=numeric_entries,
            prompt_tables=prompt_tables,
            prompt_index_entries=prompt_index_entries,
        )
        if self.persistent_path is None:
            weakref.finalize(owner, _unlink_ignoring_missing, backing_path)
        self.attach(owner)
        return total_bytes

    def attach(self, owner: Any) -> None:
        """Attach the configured owner attributes as read-only views into the backing file."""
        assert self.store is not None
        buffer = np.memmap(self.store.path, dtype=np.uint8, mode="r") if os.path.getsize(self.store.path) > 0 else None
        for attr, entry in self.store.dataset_wide_array_entries.items():
            setattr(owner, attr, _view_array(buffer, entry))
        for attr, entries in self.store.numeric_entries.items():
            setattr(owner, attr, [None if entry is None else _view_array(buffer, entry) for entry in entries])
        for attr, tables in self.store.prompt_tables.items():
            setattr(
                owner,
                attr,
                [
                    _DedupedPromptList(table, _view_array(buffer, entry))
                    for table, entry in zip(tables, self.store.prompt_index_entries[attr], strict=True)
                ],
            )

    def _require_free_space(self, directory: str, additional_bytes: int) -> None:
        stats = os.statvfs(directory)
        free_bytes = stats.f_bavail * stats.f_frsize
        required_bytes = self.minimum_free_bytes + additional_bytes
        if free_bytes < required_bytes:
            raise OSError(
                errno.ENOSPC,
                f"Shared-array backing needs {additional_bytes:,} bytes while preserving "
                f"{self.minimum_free_bytes:,} free bytes, but {directory!r} has {free_bytes:,} bytes free.",
                directory,
            )
