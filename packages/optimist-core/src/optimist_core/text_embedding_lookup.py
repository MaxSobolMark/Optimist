"""Prompt-to-embedding lookup transform for video prediction training.

Embeddings are packed into a single `.npy` per source directory and accessed
via `numpy.memmap` (through `np.load(..., mmap_mode="r")`). DataLoader workers
then share the backing storage via the OS page cache, instead of each
unpickling its own copy of the embedding dict (which on RoboCOIN
was ~11 GiB per worker and caused host-RAM OOMs under `num_workers>0`).

Pack layout (per source directory), placed under
`~/.cache/optimist/_prompt_embedding_packs/<short-hash>/`:

    _pack.npy              [total_rows, dim] bfloat16 — all embeddings
                           concatenated along axis 0
    _pack_index.json       {normalized_prompt: [start_row, end_row]} —
                           applies to both `_pack.npy` and `_pack_mask.npy`
    _pack_mask.npy         [total_rows] bool — all token masks concatenated
    _pack_meta.json        {"dim": int, "dtype": "bfloat16",
                            "has_masks": true, "manifest_hash": str,
                            "embeddings_dir": str,
                            "manifest_file": str}

Manifest hash is used to invalidate stale packs when the upstream prompt list
changes; a hash mismatch (or a missing `_pack.npy`) triggers a rebuild.

A source directory may instead ship a prebuilt valid-token pack (written by
`write_valid_token_pack`) next to its manifest. Its `_pack.npy` holds only each
prompt's valid token rows, which are always a prefix of the padded sequence;
there is no `_pack_mask.npy`, and `_pack_meta.json` records `"format": 2` and
`seq_len`. Lookups zero-pad back to `[seq_len, dim]` and rebuild the prefix
mask. A host then downloads three files per directory instead of an embedding
and a mask `.npy` per prompt.
"""

import bisect
import collections
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import pathlib
import random
import tempfile
from typing import Any, BinaryIO, Literal
import urllib.parse

import filelock
import ml_dtypes
import numpy as np

from optimist_core import array_typing as at
import optimist_core.download as _download
import optimist_core.prompt_text as _prompt_text

logger = logging.getLogger(__name__)

_PACK_FILENAME = "_pack.npy"
_PACK_INDEX_FILENAME = "_pack_index.json"
_PACK_MASK_FILENAME = "_pack_mask.npy"
_PACK_META_FILENAME = "_pack_meta.json"
_PACK_ROOT_SUBDIR = "_prompt_embedding_packs"
_TRUST_EXISTING_PACKS_ENV = "OPTIMIST_TRUST_EXISTING_PROMPT_EMBEDDING_PACKS"
_VALID_TOKEN_PACK_FORMAT = 2

# Sample key whose true value marks prompts to use as they are (e.g. play-by-play steps, which have no variants), so
# `PromptVariantSampler` leaves them alone. The variant sampler, the embedding lookup and the online prompt tokenizer
# each drop the key, so it never reaches a batch.
VERBATIM_PROMPTS_KEY = "verbatim_prompts"
# The batch keys of a request's text: the embeddings and the mask of the slot the experts read, and, when the prompts
# are packed into slots, the token ids to encode, each slot's token mask and the slot each latent reads.
TEXT_EMBEDDINGS_KEY = "text_embeddings"
TEXT_EMBEDDINGS_MASK_KEY = "text_embeddings_mask"
TEXT_TOKEN_IDS_KEY = "text_token_ids"
LATENT_TEXT_MASKS_KEY = "latent_text_masks"
LATENT_TEXT_SLOTS_KEY = "latent_text_slots"
# What a client that packs its own prompts sends, and a server that builds them would silently overwrite.
CLIENT_PACKED_TEXT_KEYS = (
    TEXT_EMBEDDINGS_KEY,
    TEXT_EMBEDDINGS_MASK_KEY,
    TEXT_TOKEN_IDS_KEY,
    LATENT_TEXT_MASKS_KEY,
    LATENT_TEXT_SLOTS_KEY,
)


def prompt_to_string(prompt: Any) -> str:
    """A sample's prompt field (str, bytes or 0-d array) as a string."""
    if isinstance(prompt, bytes):
        return prompt.decode("utf-8")
    if isinstance(prompt, np.ndarray):
        if prompt.shape != ():
            raise ValueError(f"Expected scalar prompt array, got shape {prompt.shape}")
        prompt = prompt.item()
    if isinstance(prompt, np.bytes_):
        return prompt.tobytes().decode("utf-8")
    return str(prompt)


def offsets_in_whole_frames(offsets: Sequence[float], fps: float) -> list[int]:
    """Continuous-time `offsets` (seconds) rounded up to whole frames at `fps`.

    The 1e-6 epsilon absorbs IEEE-754 drift (e.g. `0.1 * 30 = 3.0000...0017`) so already-aligned offsets aren't bumped
    up by a full frame. The training loader reads each latent's frames this way, so serving does too.
    """
    return [math.ceil(offset * fps - 1e-6) for offset in offsets]


def majority_latent_prompts(
    frame_prompts_per_latent: Sequence[Sequence[str]], *, leading_prompt: str, drops_prompt: Callable[[str], bool]
) -> tuple[str, ...]:
    """The prompt each latent reads, from the prompt each of the frames it covers carries.

    A latent takes the usable prompt most of its frames carry (the later one on a tie). A frame's prompt is unusable
    when it is empty or `drops_prompt` rejects it. A latent without a usable frame keeps the previous latent's
    prompt, and the leading ones without usable frames take `leading_prompt`. This is the one rule both the training
    loader (`BaseLeRobotRlDataset._latent_prompts`) and a serving request's prompt schedule apply.
    """
    previous_prompt = leading_prompt
    prompts = []
    for frame_prompts in frame_prompts_per_latent:
        usable = [prompt for prompt in frame_prompts if prompt and not drops_prompt(prompt)]
        if usable:
            counts = collections.Counter(usable)
            highest_count = max(counts.values())
            previous_prompt = next(prompt for prompt in reversed(usable) if counts[prompt] == highest_count)
        prompts.append(previous_prompt)
    return tuple(prompts)


def join_path(base_path: str, leaf_name: str) -> str:
    """`leaf_name` inside `base_path`, a local directory (`~` expanded) or a URL such as `gs://...`."""
    parsed = urllib.parse.urlparse(base_path)
    if parsed.scheme:
        return f"{base_path.rstrip('/')}/{leaf_name}"
    return str(pathlib.Path(base_path).expanduser() / leaf_name)


def _pack_dir_for(embeddings_dir: str, manifest_file: str) -> pathlib.Path:
    """Stable local cache directory for the pack derived from a source URL."""
    # Hash on (embeddings_dir, manifest_file) so different manifests from the
    # same dir get distinct caches.
    digest = hashlib.sha256(f"{embeddings_dir}|{manifest_file}".encode()).hexdigest()[:16]
    return _download.get_cache_dir() / _PACK_ROOT_SUBDIR / digest


def _manifest_hash(manifest: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _atomic_write(path: pathlib.Path, write: Callable[[BinaryIO], None]) -> None:
    """Atomically replace `path` with the bytes produced by `write(file_obj)`.

    Per-process tmp name so concurrent DataLoader workers don't clobber each
    other's writes (a shared `.tmp` path would race: A renames first, B's
    rename then fails because the tmp file is gone).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
        raise


def _load_prompt_manifest(embeddings_dir: str, manifest_file: str) -> dict[str, str]:
    manifest_source = join_path(embeddings_dir, manifest_file)
    manifest_path = _download.maybe_download(manifest_source)
    with open(manifest_path) as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected prompt manifest to be a dict, got {type(manifest)}")
    for prompt_key, prompt_text in manifest.items():
        if not isinstance(prompt_key, str):
            raise ValueError(f"Prompt key must be string, got {type(prompt_key)}")
        if not isinstance(prompt_text, str):
            raise ValueError(f"Prompt text must be string, got {type(prompt_text)} for key {prompt_key!r}")
    return manifest


def _build_pack(embeddings_dir: str, manifest_file: str, pack_dir: pathlib.Path) -> None:
    """Download all per-prompt `.npy` files, concatenate into one pack, write atomically.

    Kept simple on purpose: download → load-and-cast → concatenate → save. At
    ~4.7k RoboCOIN prompts this runs once (seconds to a minute), then every
    subsequent process on the same host reuses the pack via memmap.
    """
    manifest = _load_prompt_manifest(embeddings_dir, manifest_file)

    emb_sources = {k: join_path(embeddings_dir, f"{k}.npy") for k in manifest}
    mask_sources = {k: join_path(embeddings_dir, f"{k}.mask.npy") for k in manifest}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        emb_local = dict(zip(emb_sources, executor.map(_download.maybe_download, emb_sources.values()), strict=True))
        mask_local = dict(zip(mask_sources, executor.map(_download.maybe_download, mask_sources.values()), strict=True))

    embeddings: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    index: dict[str, list[int]] = {}
    row_cursor = 0
    dim: int | None = None

    for prompt_key, prompt_text in manifest.items():
        emb = np.load(emb_local[prompt_key])
        if emb.ndim == 3 and emb.shape[0] == 1:
            emb = emb[0]
        if emb.ndim != 2:
            raise ValueError(
                "Text embedding must have shape [seq, dim] or [1, seq, dim]; "
                f"got {emb.shape} for {emb_local[prompt_key]}"
            )
        emb = emb.astype(ml_dtypes.bfloat16)
        if dim is None:
            dim = emb.shape[1]
        elif emb.shape[1] != dim:
            raise ValueError(
                f"All embeddings must share the same hidden dim; got {emb.shape[1]} vs {dim} for {prompt_key!r}"
            )

        normalized = _prompt_text.normalize_prompt(prompt_text)
        embeddings.append(emb)
        index[normalized] = [row_cursor, row_cursor + emb.shape[0]]

        mask_path = mask_local[prompt_key]
        mask = np.load(mask_path)
        if mask.ndim == 2 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim != 1 or mask.shape[0] != emb.shape[0]:
            raise ValueError(f"Mask shape {mask.shape} incompatible with embedding shape {emb.shape} at {mask_path}")
        masks.append(mask.astype(np.bool_))

        row_cursor += emb.shape[0]

    if not embeddings:
        raise ValueError(f"Manifest {manifest_file} at {embeddings_dir} is empty")

    pack_dir.mkdir(parents=True, exist_ok=True)
    # `np.save`/`np.load` don't cleanly round-trip `ml_dtypes.bfloat16`: it
    # serializes as `V2` (opaque 2-byte void) and mmap-load returns that same
    # opaque dtype, losing numerical semantics. Store the raw bytes as
    # `uint16` on disk (same width) and `.view(bfloat16)` after mmap to
    # recover a zero-copy bfloat16 view.
    packed = np.concatenate(embeddings, axis=0).view(np.uint16)
    packed_masks = np.concatenate(masks, axis=0)
    embeddings.clear()
    masks.clear()
    # Remote sources are first downloaded into the local cache. Remove those
    # cached per-prompt files after packing so the atomic write has enough
    # temporary disk space; local source files remain untouched.
    if urllib.parse.urlparse(embeddings_dir).scheme:
        for path in emb_local.values():
            path.unlink(missing_ok=True)
        for path in mask_local.values():
            path.unlink(missing_ok=True)
    _atomic_write(pack_dir / _PACK_FILENAME, lambda f: np.save(f, packed, allow_pickle=False))
    _atomic_write(pack_dir / _PACK_INDEX_FILENAME, lambda f: f.write(json.dumps(index).encode()))
    _atomic_write(pack_dir / _PACK_MASK_FILENAME, lambda f: np.save(f, packed_masks, allow_pickle=False))

    meta = {
        "dim": dim,
        "dtype": "bfloat16",
        "has_masks": True,
        "manifest_hash": _manifest_hash(manifest),
        "embeddings_dir": embeddings_dir,
        "manifest_file": manifest_file,
    }
    _atomic_write(pack_dir / _PACK_META_FILENAME, lambda f: f.write(json.dumps(meta).encode()))


def write_valid_token_pack(
    pack_dir: pathlib.Path,
    manifest: dict[str, str],
    valid_embeddings: Iterable[tuple[str, at.Float[np.ndarray, "valid_tokens dim"]]],
    *,
    total_rows: int,
    seq_len: int,
    dim: int,
) -> None:
    """Write a format-2 pack holding only each prompt's valid token rows into `pack_dir`.

    `manifest` is the store's `{key: prompt_text}` manifest. `valid_embeddings` yields `(prompt_text, rows)`,
    one entry per distinct manifest prompt; `total_rows` must equal the summed token counts so the pack can be
    streamed into a preallocated memmap. Rows are stored as bfloat16 and keyed by normalized prompt text like
    packs built from per-prompt files; the meta records the manifest hash so a store's manifest and pack cannot
    drift apart unnoticed. Writes `_pack.npy`, `_pack_index.json` and `_pack_meta.json` with the default
    (umask-derived) file mode.
    """
    pack_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=_PACK_FILENAME + ".", suffix=".tmp", dir=pack_dir)
    os.close(fd)
    index: dict[str, list[int]] = {}
    try:
        packed = np.lib.format.open_memmap(tmp_name, mode="w+", dtype=np.uint16, shape=(total_rows, dim))
        row_cursor = 0
        for prompt_text, rows in valid_embeddings:
            normalized = _prompt_text.normalize_prompt(prompt_text)
            if normalized in index:
                raise ValueError(f"Prompt {prompt_text!r} normalizes to an already packed prompt {normalized!r}.")
            if rows.ndim != 2 or rows.shape[1] != dim or not 1 <= rows.shape[0] <= seq_len:
                raise ValueError(f"Expected [1..{seq_len}, {dim}] valid rows for {prompt_text!r}, got {rows.shape}.")
            end = row_cursor + rows.shape[0]
            if end > total_rows:
                raise ValueError(f"Valid rows exceed the declared total of {total_rows}.")
            packed[row_cursor:end] = rows.astype(ml_dtypes.bfloat16).view(np.uint16)
            index[normalized] = [row_cursor, end]
            row_cursor = end
        if row_cursor != total_rows:
            raise ValueError(f"Packed {row_cursor} valid rows, expected {total_rows}.")
        num_manifest_prompts = len({_prompt_text.normalize_prompt(text) for text in manifest.values()})
        if len(index) != num_manifest_prompts:
            raise ValueError(
                f"Packed {len(index)} prompts, but the manifest holds {num_manifest_prompts} distinct ones."
            )
        packed.flush()
        del packed
        os.replace(tmp_name, pack_dir / _PACK_FILENAME)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
        raise
    _atomic_write(pack_dir / _PACK_INDEX_FILENAME, lambda f: f.write(json.dumps(index).encode()))
    meta = {
        "format": _VALID_TOKEN_PACK_FORMAT,
        "seq_len": seq_len,
        "dim": dim,
        "dtype": "bfloat16",
        "has_masks": True,
        "manifest_hash": _manifest_hash(manifest),
    }
    _atomic_write(pack_dir / _PACK_META_FILENAME, lambda f: f.write(json.dumps(meta).encode()))
    # `mkstemp` creates owner-only files; a prebuilt pack is a shared store, so apply the default file mode.
    umask = os.umask(0)
    os.umask(umask)
    for name in (_PACK_FILENAME, _PACK_INDEX_FILENAME, _PACK_META_FILENAME):
        os.chmod(pack_dir / name, 0o666 & ~umask)


def _prebuilt_pack_dir(embeddings_dir: str, manifest: dict[str, str]) -> pathlib.Path | None:
    """Materialize a source directory's prebuilt valid-token pack locally, or return None if it has none.

    Raises if the pack's format is unknown or it was written for a different manifest.
    """
    try:
        meta_path = _download.maybe_download(join_path(embeddings_dir, _PACK_META_FILENAME))
    except FileNotFoundError:
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    if meta.get("format") != _VALID_TOKEN_PACK_FORMAT:
        raise ValueError(f"Unsupported prebuilt prompt-embedding pack format {meta.get('format')!r} at {meta_path}.")
    if meta.get("manifest_hash") != _manifest_hash(manifest):
        raise ValueError(f"Prebuilt pack at {embeddings_dir} was written for a different prompt manifest.")
    for leaf_name in (_PACK_INDEX_FILENAME, _PACK_FILENAME):
        _download.maybe_download(join_path(embeddings_dir, leaf_name))
    return meta_path.parent


def _ensure_pack(embeddings_dir: str, manifest_file: str) -> pathlib.Path:
    """Return a pack directory for (embeddings_dir, manifest_file), building if stale/absent.

    A prebuilt valid-token pack in the source directory takes precedence over building from per-prompt files.
    """
    pack_dir = _pack_dir_for(embeddings_dir, manifest_file)
    meta_path = pack_dir / _PACK_META_FILENAME
    pack_path = pack_dir / _PACK_FILENAME

    if os.getenv(_TRUST_EXISTING_PACKS_ENV) == "1":
        prebuilt_dir = _download.cached_path_for(embeddings_dir)
        if (prebuilt_dir / _PACK_META_FILENAME).exists():
            missing_paths = [
                str(prebuilt_dir / name)
                for name in (_PACK_INDEX_FILENAME, _PACK_FILENAME)
                if not (prebuilt_dir / name).exists()
            ]
            if missing_paths:
                raise FileNotFoundError(
                    "Trusted prebuilt prompt-embedding pack is incomplete after coordinated validation; "
                    f"missing {missing_paths} for {embeddings_dir!r}."
                )
            return prebuilt_dir
        required_paths = [meta_path, pack_path, pack_dir / _PACK_INDEX_FILENAME, pack_dir / _PACK_MASK_FILENAME]
        if meta_path.exists():
            with open(meta_path) as f:
                trusted_meta = json.load(f)
            if trusted_meta.get("has_masks") is not True:
                raise ValueError(
                    "Trusted prompt-embedding pack predates required token masks; "
                    f"rebuild the pack for {embeddings_dir!r} before enabling {_TRUST_EXISTING_PACKS_ENV}."
                )
        missing_paths = [str(path) for path in required_paths if not path.exists()]
        if missing_paths:
            raise FileNotFoundError(
                "Trusted prompt-embedding pack is incomplete after coordinated validation; "
                f"missing {missing_paths} for {embeddings_dir!r}."
            )
        return pack_dir

    def _meta_matches(manifest: dict[str, str]) -> bool:
        if not (meta_path.exists() and pack_path.exists()):
            return False
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("has_masks") is not True or not (pack_dir / _PACK_MASK_FILENAME).exists():
            return False
        return meta.get("manifest_hash") == _manifest_hash(manifest)

    manifest = _load_prompt_manifest(embeddings_dir, manifest_file)
    prebuilt_dir = _prebuilt_pack_dir(embeddings_dir, manifest)
    if prebuilt_dir is not None:
        return prebuilt_dir
    if _meta_matches(manifest):
        return pack_dir

    # Serialize concurrent build attempts (e.g. 4 DataLoader workers per host
    # all hitting a stale pack at startup): each rebuild needs ~10GB of tmp
    # space, and racing builds will blow past the TPU root volume.
    pack_dir.mkdir(parents=True, exist_ok=True)
    with filelock.FileLock(pack_dir / "_pack.lock"):
        if _meta_matches(manifest):
            return pack_dir
        _build_pack(embeddings_dir, manifest_file, pack_dir)
    return pack_dir


def trust_existing_packs() -> None:
    """Make later lookups use materialized packs without checking their source manifests.

    The caller must first coordinate validation of every shared pack that this
    process may read.
    """
    os.environ[_TRUST_EXISTING_PACKS_ENV] = "1"


def pack_latent_prompt_embeddings(
    prompt_embeddings: Sequence[tuple[at.Float[np.ndarray, "seq dim"], at.Bool[np.ndarray, " seq"]]],
    latent_prompt_indices: Sequence[int],
    *,
    num_slots: int,
    seq_len: int,
) -> dict[str, np.ndarray]:
    """Pack per-latent prompts into the one text buffer the joint video model reads.

    `prompt_embeddings` pairs each prompt's embedding with the mask of its valid rows, and `latent_prompt_indices[i]` is
    the prompt video latent `i` reads (the observation latents first, then the prediction latents). Prompt 0 is the
    sample's own prompt: it takes slot 0 whatever the latents read, so `text_embeddings_mask` selects it. Every other
    prompt a latent reads takes the next slot, in order of first use; a prompt no latent reads is not packed.

    Returns `text_embeddings` `[seq_len, dim]` holding the valid rows of the packed prompts back to back in slot
    order; `text_embeddings_mask` `[seq_len]` marking prompt 0's rows; `latent_text_masks` `[num_slots, seq_len]`
    marking each slot's rows; and int32 `latent_text_slots` `[len(latent_prompt_indices)]` giving each latent's slot.

    Raises if the prompts differ in shape, an index is out of range, more distinct prompts are read than there are
    slots, or their valid rows do not fit in `seq_len`.
    """
    if num_slots < 1:
        raise ValueError(f"num_slots must be positive, got {num_slots}.")
    if not prompt_embeddings:
        raise ValueError("At least one prompt (the sample's own) is required.")
    embedding_shape = (seq_len, prompt_embeddings[0][0].shape[1])
    for index, (embedding, mask) in enumerate(prompt_embeddings):
        if embedding.shape != embedding_shape or mask.shape != (seq_len,) or mask.dtype != np.bool_:
            raise ValueError(
                f"Prompt {index} must be an embedding of shape {embedding_shape} with a bool mask of shape "
                f"({seq_len},), got {embedding.shape} with a {mask.dtype} mask of shape {mask.shape}."
            )
    for latent, prompt_index in enumerate(latent_prompt_indices):
        if not 0 <= prompt_index < len(prompt_embeddings):
            raise ValueError(
                f"Latent {latent} reads prompt {prompt_index}, but only {len(prompt_embeddings)} prompts were given."
            )
    slot_of_prompt = {0: 0}
    for prompt_index in latent_prompt_indices:
        slot_of_prompt.setdefault(prompt_index, len(slot_of_prompt))
    if len(slot_of_prompt) > num_slots:
        raise ValueError(
            f"The latents read {len(slot_of_prompt)} distinct prompts, more than the {num_slots} prompt slots."
        )
    packed = np.zeros(embedding_shape, prompt_embeddings[0][0].dtype)
    slot_masks = np.zeros((num_slots, seq_len), dtype=bool)
    num_rows = 0
    for prompt_index, slot in sorted(slot_of_prompt.items(), key=lambda item: item[1]):
        embedding, mask = prompt_embeddings[prompt_index]
        rows = embedding[mask]
        if num_rows + len(rows) > seq_len:
            raise ValueError(
                f"The valid rows of the {len(slot_of_prompt)} packed prompts exceed the {seq_len}-row text buffer."
            )
        packed[num_rows : num_rows + len(rows)] = rows
        slot_masks[slot, num_rows : num_rows + len(rows)] = True
        num_rows += len(rows)
    return {
        TEXT_EMBEDDINGS_KEY: packed,
        TEXT_EMBEDDINGS_MASK_KEY: slot_masks[0].copy(),
        LATENT_TEXT_MASKS_KEY: slot_masks,
        LATENT_TEXT_SLOTS_KEY: np.asarray([slot_of_prompt[index] for index in latent_prompt_indices], dtype=np.int32),
    }


class _Pack:
    """Thin memmap-backed accessor for one source directory's embeddings.

    `get` returns memmap views for packs built from per-prompt files, and a zero-padded per-call copy
    for valid-token packs.
    """

    def __init__(self, pack_dir: pathlib.Path) -> None:
        with open(pack_dir / _PACK_META_FILENAME) as f:
            self.meta: dict[str, Any] = json.load(f)
        with open(pack_dir / _PACK_INDEX_FILENAME) as f:
            self.index: dict[str, list[int]] = json.load(f)
        # On-disk layout is `uint16`; re-view as `bfloat16` (zero-copy).
        raw = np.load(pack_dir / _PACK_FILENAME, mmap_mode="r", allow_pickle=False)
        self.embeddings = raw.view(ml_dtypes.bfloat16)
        self.valid_tokens_only = self.meta.get("format") == _VALID_TOKEN_PACK_FORMAT
        if self.valid_tokens_only:
            self.seq_len = int(self.meta["seq_len"])
            self.masks = None
        else:
            self.masks = np.load(pack_dir / _PACK_MASK_FILENAME, mmap_mode="r", allow_pickle=False)

    def get(self, normalized_prompt: str) -> tuple[at.Float[np.ndarray, "seq dim"], at.Bool[np.ndarray, " seq"]] | None:
        offsets = self.index.get(normalized_prompt)
        if offsets is None:
            return None
        start, end = offsets
        if not self.valid_tokens_only:
            assert self.masks is not None
            return self.embeddings[start:end], self.masks[start:end]
        emb = np.zeros((self.seq_len, self.embeddings.shape[1]), dtype=ml_dtypes.bfloat16)
        emb[: end - start] = self.embeddings[start:end]
        return emb, np.arange(self.seq_len) < end - start

    @property
    def sequence_shape(self) -> tuple[int, int]:
        """Shape `(seq, dim)` of every embedding this pack returns."""
        if self.valid_tokens_only:
            return (self.seq_len, self.embeddings.shape[1])
        start, end = next(iter(self.index.values()))
        return (end - start, self.embeddings.shape[1])


class PromptAllowlist:
    """Reject any request whose prompt is outside a fixed set, before its embedding is looked up.

    An embedding store can hold more prompts than a deployment should accept (e.g. training-only
    task strings beside the subtask strings a policy was trained to follow). Prompts are compared in
    the lookup's normalized form, so a request spelled differently from the allowed string but
    resolving to the same embedding is accepted.
    """

    def __init__(self, allowed_prompts: Sequence[str]) -> None:
        if not allowed_prompts:
            raise ValueError("A prompt allowlist needs at least one prompt.")
        self.allowed_prompts = tuple(allowed_prompts)
        self._normalized_prompts = frozenset(_prompt_text.normalize_prompt(prompt) for prompt in self.allowed_prompts)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "prompt" not in data:
            raise KeyError("Expected key 'prompt' for the prompt allowlist.")
        prompt = prompt_to_string(data["prompt"])
        if _prompt_text.normalize_prompt(prompt) not in self._normalized_prompts:
            raise ValueError(f"Prompt {prompt!r} is not one of the accepted prompts: {list(self.allowed_prompts)}.")
        return data


class PromptTextEmbeddingLookup:
    """Attach precomputed text embeddings by prompt text.

    Backed by a `numpy.memmap` per source directory so DataLoader workers
    share the embedding storage via the OS page cache rather than each
    unpickling a full in-memory copy. Supports multiple embedding directories
    for joint training where later directories override earlier ones on
    prompt-key collision.

    With `num_latent_text_slots`, each sample also carries `latent_prompts`, the prompt of every video latent.
    Their distinct prompts are packed into the one `text_embeddings` buffer, the sample's own prompt first, so
    `text_embeddings_mask` still selects exactly that prompt; `latent_text_masks` `[slots, seq]` marks each
    prompt's rows and `latent_text_slots` `[latents]` the prompt each latent reads. A latent whose prompt has no
    embedding, or does not fit in the remaining slots or rows, reads the previous latent's prompt (the first latent
    the sample's).
    """

    def __init__(
        self,
        embeddings_dir: str | tuple[str, ...],
        manifest_file: str = "prompts.json",
        *,
        num_latent_text_slots: int | None = None,
    ) -> None:
        if num_latent_text_slots is not None and num_latent_text_slots < 1:
            raise ValueError(f"num_latent_text_slots must be positive, got {num_latent_text_slots}.")
        self.embeddings_dir = embeddings_dir
        self.manifest_file = manifest_file
        self.num_latent_text_slots = num_latent_text_slots
        # Process-local caches, rebuilt on each unpickle.
        self._packs: list[_Pack] | None = None
        self._prompt_pack_index: dict[str, int] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Ship only config across the pickle boundary; memmap views are opened
        # lazily per-process inside `_ensure_loaded`.
        return {
            "embeddings_dir": self.embeddings_dir,
            "manifest_file": self.manifest_file,
            "num_latent_text_slots": self.num_latent_text_slots,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.embeddings_dir = state["embeddings_dir"]
        self.manifest_file = state["manifest_file"]
        self.num_latent_text_slots = state["num_latent_text_slots"]
        self._packs = None
        self._prompt_pack_index = None

    def _ensure_loaded(self) -> None:
        if self._packs is not None:
            return
        dirs = (self.embeddings_dir,) if isinstance(self.embeddings_dir, str) else self.embeddings_dir
        packs: list[_Pack] = []
        prompt_to_pack: dict[str, int] = {}
        for i, d in enumerate(dirs):
            pack = _Pack(_ensure_pack(d, self.manifest_file))
            packs.append(pack)
            for prompt in pack.index:
                prompt_to_pack[prompt] = i  # later dirs override
        self._packs = packs
        self._prompt_pack_index = prompt_to_pack

    def _get(
        self, normalized_prompt: str
    ) -> tuple[at.Float[np.ndarray, "seq dim"], at.Bool[np.ndarray, " seq"]] | None:
        self._ensure_loaded()
        assert self._packs is not None
        assert self._prompt_pack_index is not None
        pack_idx = self._prompt_pack_index.get(normalized_prompt)
        if pack_idx is None:
            return None
        return self._packs[pack_idx].get(normalized_prompt)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "prompt" not in data:
            raise KeyError("Expected key 'prompt' for text embedding lookup.")
        data = dict(data)
        data.pop(VERBATIM_PROMPTS_KEY, None)
        prompt = _prompt_text.normalize_prompt(prompt_to_string(data["prompt"]))
        result = self._get(prompt)
        if result is None:
            dirs = (self.embeddings_dir,) if isinstance(self.embeddings_dir, str) else self.embeddings_dir
            raise KeyError(
                f"Prompt {prompt!r} not found in embedding manifest(s) for {dirs}. "
                f"Available prompt count: {self.num_embeddings}"
            )
        emb, mask = result
        if self.num_latent_text_slots is None:
            return {**data, TEXT_EMBEDDINGS_KEY: emb, TEXT_EMBEDDINGS_MASK_KEY: mask}
        if "latent_prompts" not in data:
            raise KeyError("Expected key 'latent_prompts' for per-latent text embeddings.")
        latent_prompts = data.pop("latent_prompts")
        data.update(self._pack_latent_prompts(prompt, emb, mask, latent_prompts))
        return data

    def _pack_latent_prompts(
        self,
        prompt: str,
        embedding: at.Float[np.ndarray, "seq dim"],
        mask: at.Bool[np.ndarray, " seq"],
        latent_prompts: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Pack `prompt` (normalized) and the distinct prompts of `latent_prompts` into one text buffer.

        Returns what `pack_latent_prompt_embeddings` does for the prompts that fit: the sample's own prompt in slot
        0, then each latent prompt that has an embedding and fits in the remaining slots and rows, and for every
        latent the slot of its own prompt or, when it was not packed, of the previous latent.
        """
        assert self.num_latent_text_slots is not None
        prompt_embeddings = [(embedding, mask)]
        index_of_prompt = {prompt: 0}
        num_rows = int(mask.sum())
        latent_prompt_indices = []
        prompt_index = 0
        for latent_prompt in latent_prompts:
            latent_key = _prompt_text.normalize_prompt(prompt_to_string(latent_prompt))
            if latent_key not in index_of_prompt and len(index_of_prompt) < self.num_latent_text_slots:
                found = self._get(latent_key)
                if found is not None:
                    latent_rows = int(found[1].sum())
                    if num_rows + latent_rows <= embedding.shape[0]:
                        index_of_prompt[latent_key] = len(prompt_embeddings)
                        prompt_embeddings.append(found)
                        num_rows += latent_rows
            prompt_index = index_of_prompt.get(latent_key, prompt_index)
            latent_prompt_indices.append(prompt_index)
        return pack_latent_prompt_embeddings(
            prompt_embeddings,
            latent_prompt_indices,
            num_slots=self.num_latent_text_slots,
            seq_len=embedding.shape[0],
        )

    def get_embedding_and_mask(
        self, prompt: str
    ) -> tuple[at.Float[np.ndarray, "seq dim"], at.Bool[np.ndarray, " seq"]] | None:
        """Look up an embedding and its token mask. Returns None if not found."""
        return self._get(_prompt_text.normalize_prompt(prompt))

    @property
    def num_embeddings(self) -> int:
        """Number of available embeddings across all configured directories."""
        self._ensure_loaded()
        assert self._prompt_pack_index is not None
        return len(self._prompt_pack_index)

    @property
    def embedding_shape(self) -> tuple[int, ...]:
        """Shape of a representative embedding (seq, dim)."""
        self._ensure_loaded()
        assert self._packs is not None
        return self._packs[0].sequence_shape


type PromptVariantMode = Literal["sample", "canonical"]


class PromptVariantSampler:
    """Replace a dataset sample's prompt with a rewritten variant before the embedding lookup.

    The variants file is a JSON object from source prompt (matched after the embedding lookup's
    normalization) to `[canonical, paraphrase, ...]`: the canonical entry is the prompt rewritten into the
    instruction style shared by every dataset (the house style), the rest are meaning-preserving paraphrases.
    "sample" draws uniformly over all variants of each sample (training augmentation); "canonical" always
    uses the house-style rewrite.

    Only samples whose `dataset_id` is in `dataset_ids` are rewritten, so a joint mix can hold sub-datasets
    whose prompts have no variants. Inputs without a `dataset_id` are policy-inference requests rather than
    dataset samples and pass through unchanged. Within the covered datasets, a prompt without variants is an
    error, so a stale variants file cannot silently train on unnormalized prompts. Samples marked with
    `VERBATIM_PROMPTS_KEY` keep their prompts (the mark is consumed). With `drop_dataset_id`, `dataset_id` is removed
    from every sample that carries one; set it when no later transform reads the id.
    """

    def __init__(
        self,
        variants_path: str,
        dataset_ids: frozenset[str],
        mode: PromptVariantMode = "sample",
        *,
        drop_dataset_id: bool = False,
    ) -> None:
        if mode not in ("sample", "canonical"):
            raise ValueError(f"Unknown prompt variant mode {mode!r}.")
        if not dataset_ids:
            raise ValueError("PromptVariantSampler needs the dataset ids whose prompts it rewrites.")
        self.variants_path = variants_path
        self.dataset_ids = dataset_ids
        self.mode = mode
        self.drop_dataset_id = drop_dataset_id
        self._variants: dict[str, list[str]] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # The variants are reloaded lazily in each worker rather than pickled.
        return {**self.__dict__, "_variants": None}

    def _ensure_loaded(self) -> dict[str, list[str]]:
        if self._variants is None:
            with open(_download.maybe_download(self.variants_path)) as f:
                raw = json.load(f)
            if not isinstance(raw, dict) or not all(isinstance(v, list) and v for v in raw.values()):
                raise ValueError(f"Expected {self.variants_path} to map prompts to non-empty variant lists.")
            self._variants = {_prompt_text.normalize_prompt(source): variants for source, variants in raw.items()}
        return self._variants

    def variants(self, prompt: str) -> list[str] | None:
        """`[canonical, paraphrase, ...]` for a source prompt, or None when the file has none for it.

        Matches after the embedding lookup's normalization and ignores `dataset_ids`. The first call loads
        the variants file.
        """
        return self._ensure_loaded().get(_prompt_text.normalize_prompt(prompt))

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        data = dict(data)
        verbatim = bool(data.pop(VERBATIM_PROMPTS_KEY, False))
        if "dataset_id" not in data:
            return data
        dataset_id = prompt_to_string(data["dataset_id"])
        if self.drop_dataset_id:
            del data["dataset_id"]
        if dataset_id not in self.dataset_ids or verbatim:
            return data
        if "prompt" not in data:
            raise KeyError(f"Expected key 'prompt' for prompt variant sampling of dataset {dataset_id!r}.")
        source = _prompt_text.normalize_prompt(prompt_to_string(data["prompt"]))
        variants = self._ensure_loaded().get(source)
        if variants is None:
            raise KeyError(f"Prompt {source!r} of dataset {dataset_id!r} has no variants in {self.variants_path}.")
        data["prompt"] = self._draw(variants)
        if "latent_prompts" in data:
            data["latent_prompts"] = self._latent_variants(source, data["prompt"], data["latent_prompts"])
        return data

    def _draw(self, variants: list[str]) -> str:
        return variants[0] if self.mode == "canonical" else random.choice(variants)

    def _latent_variants(self, source: str, prompt_variant: str, latent_prompts: Sequence[str]) -> tuple[str, ...]:
        """Each latent prompt's variant, drawn once per distinct prompt so latents sharing a prompt share a variant.

        A latent whose prompt is the sample's source prompt `source` gets the sample's drawn `prompt_variant`. A
        latent prompt without variants is unusable and reads the previous latent's (the first latent's falls back to
        the sample's).
        """
        drawn: dict[str, str | None] = {source: prompt_variant}
        variant = prompt_variant
        result = []
        for latent_prompt in latent_prompts:
            key = _prompt_text.normalize_prompt(prompt_to_string(latent_prompt))
            if key not in drawn:
                variants = self._ensure_loaded().get(key)
                drawn[key] = None if variants is None else self._draw(variants)
            drawn_variant = drawn[key]
            if drawn_variant is not None:
                variant = drawn_variant
            result.append(variant)
        return tuple(result)


class OppositePromptTextEmbeddingLookup:
    """Attach precomputed text embeddings for the opposite/antonym prompt.

    Uses an opposite subtasks mapping file to find the opposite prompt for each
    sample, then looks up its embedding.

    - Prompts explicitly marked as excluded (e.g., "[NO OPPOSITE]") get a zero
      embedding (consistent keys for batching, but indicates no valid opposite).
    - Prompts missing from the mapping entirely raise KeyError (indicates a bug).
    - Prompts whose opposite embedding is not found raise KeyError.

    This enables validation to compare value predictions under the original prompt
    vs the opposite prompt without runtime embedding lookups.
    """

    def __init__(
        self,
        embedding_lookup: PromptTextEmbeddingLookup,
        opposite_subtasks_path: str,
        output_key: str = "opposite_text_embeddings",
        output_mask_key: str = "opposite_text_embeddings_mask",
        prompt_output_key: str = "opposite_prompt",
    ) -> None:
        self.embedding_lookup = embedding_lookup
        self.opposite_subtasks_path = opposite_subtasks_path
        self.output_key = output_key
        self.output_mask_key = output_mask_key
        self.prompt_output_key = prompt_output_key

        mapping_path = _download.maybe_download(self.opposite_subtasks_path)
        with open(mapping_path) as f:
            opposite_mapping = json.load(f)

        if not isinstance(opposite_mapping, dict):
            raise ValueError(f"Expected opposite subtasks to be a dict, got {type(opposite_mapping)}")

        # Normalize the keys for consistent lookup. Track prompts with valid
        # opposites and those intentionally excluded.
        self._opposite_mapping: dict[str, str] = {}
        self._excluded_prompts: set[str] = set()
        for prompt, opposite in opposite_mapping.items():
            if not isinstance(prompt, str) or not isinstance(opposite, str):
                continue
            normalized_key = _prompt_text.normalize_prompt(prompt)
            if opposite.startswith("["):
                self._excluded_prompts.add(normalized_key)
                continue
            self._opposite_mapping[normalized_key] = opposite

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "prompt" not in data:
            raise KeyError("Expected key 'prompt' for opposite text embedding lookup.")

        prompt = _prompt_text.normalize_prompt(prompt_to_string(data["prompt"]))

        if prompt in self._excluded_prompts:
            zero_embedding = np.zeros(
                self.embedding_lookup.embedding_shape,
                dtype=np.float32,
            ).astype(ml_dtypes.bfloat16)
            if TEXT_EMBEDDINGS_MASK_KEY not in data:
                raise KeyError("Expected key 'text_embeddings_mask' for opposite text embedding lookup.")
            zero_mask = np.asarray(data[TEXT_EMBEDDINGS_MASK_KEY], dtype=np.bool_)
            return {
                **data,
                self.output_key: zero_embedding,
                self.output_mask_key: zero_mask,
                self.prompt_output_key: "",
            }

        opposite_prompt = self._opposite_mapping.get(prompt)

        if opposite_prompt is None:
            raise KeyError(
                f"No opposite prompt defined for {prompt!r} in {self.opposite_subtasks_path}. "
                f"Available prompts: {len(self._opposite_mapping)}"
            )

        result = self.embedding_lookup.get_embedding_and_mask(opposite_prompt)
        if result is None:
            raise KeyError(
                f"Opposite prompt {opposite_prompt!r} (for {prompt!r}) not found in embedding manifest. "
                f"Available embeddings: {self.embedding_lookup.num_embeddings}"
            )
        embedding, mask = result

        return {
            **data,
            self.output_key: embedding,
            self.output_mask_key: mask,
            self.prompt_output_key: opposite_prompt,
        }


# =============================================================================
# Serving: per-latent prompts from a timed prompt plan
# =============================================================================

PROMPT_SCHEDULE_KEY = "prompt_schedule"
# What `ScheduledLatentPrompts` leaves for `ltx_prompt_tokens.EchoLatentPromptSlots`, which turns it into the
# `latent_prompt_echo` that the reply carries (a JSON string: it passes every later transform untouched).
LATENT_PROMPT_PLAN_KEY = "latent_prompt_plan"
LATENT_PROMPT_ECHO_KEY = "latent_prompt_echo"

# A prompt planned over `[start_s, end_s)` seconds of the request's clock, the current frame being at 0.
type PromptWindow = tuple[float, float, str]
# What the latents without a usable frame read, as the training recipe left a sample's prompt: the episode prompt
# itself, or the step at the sample's start frame (see `leading_prompt_from_schedule`).
type VideoLeadingRule = Literal["episode_prompt", "start_frame_step"]


def prompt_windows(raw_schedule: Sequence[Mapping[str, Any]]) -> tuple[PromptWindow, ...]:
    """The windows of a request's `prompt_schedule`, a sequence of `{"start_s", "end_s", "prompt"}` entries, checked.

    Windows have a positive length and follow one another in time without overlapping, as the steps of a training
    step table do; a frame that two windows claim has no rule. Prompts are stripped, as the training loader strips
    step texts, and a window with a blank prompt is a gap between steps.
    """
    windows: list[PromptWindow] = []
    for index, entry in enumerate(raw_schedule):
        start_s, end_s = float(entry["start_s"]), float(entry["end_s"])
        if not (math.isfinite(start_s) and math.isfinite(end_s) and end_s > start_s):
            raise ValueError(f"prompt_schedule window {index} needs finite times with end_s > start_s, got {entry!r}.")
        if windows and start_s < windows[-1][1] - _prompt_text.WINDOW_BOUNDARY_TOLERANCE_S:
            raise ValueError(
                f"prompt_schedule window {index} starts at {start_s} s, before the previous window ends at "
                f"{windows[-1][1]} s; windows must be sorted and must not overlap."
            )
        windows.append((start_s, end_s, prompt_to_string(entry["prompt"]).strip()))
    return tuple(windows)


def schedule_end_covering_all_frames_s(latent_prompt_frame_offsets: Sequence[Sequence[float]], fps: float) -> float:
    """The end (seconds past the current frame) a schedule's last window needs to cover every frame the latents read.

    Windows are end-exclusive, so the last frame read is covered only by a window that ends after it: this is one
    frame later than that frame, and a client publishes it as the horizon its plan must reach.
    """
    last_frame = max(max(offsets_in_whole_frames(offsets, fps)) for offsets in latent_prompt_frame_offsets)
    return (last_frame + 1) / fps


def _frame_prompts(schedule: Sequence[PromptWindow], fps: float) -> Callable[[int], str]:
    """The prompt of each frame under `schedule`: its window's, "" between windows.

    Offsets and window boundaries round up to whole frames at `fps`, as the loader rounds offsets: a window covers the
    frames from its start's up to, but excluding, its end's, and a frame two windows share (their boundary within float
    drift of each other) belongs to the later one, as the loader's search over step starts picks it.
    """
    window_frames = [(*offsets_in_whole_frames((start_s, end_s), fps), prompt) for start_s, end_s, prompt in schedule]
    start_frames = [start_frame for start_frame, _, _ in window_frames]

    def prompt_at(frame: int) -> str:
        window = bisect.bisect_right(start_frames, frame) - 1
        if window < 0 or frame >= window_frames[window][1]:
            return ""
        return window_frames[window][2]

    return prompt_at


def leading_prompt_from_schedule(
    schedule: Sequence[PromptWindow],
    episode_prompt: str,
    *,
    fps: float,
    skip_prompts: Collection[str],
    leading: VideoLeadingRule = "episode_prompt",
) -> str:
    """The prompt the leading latents read when none of their frames carries a usable one.

    Without a schedule every latent reads it. `"episode_prompt"` is the recipes that leave a sample with its dataset's
    prompt: the episode prompt. In `"start_frame_step"`, the recipe whose samples take the step at their start frame as
    the prompt, the episode prompt is only what the experts read, in a slot of its own, and no latent may read it. With
    a schedule this is therefore the step at the current frame (frame 0), and the schedule is refused when it cannot
    give the video what training gave it:

    * a window prompt equals the episode prompt after the lookup's normalization, so `TokenizeLatentPrompts` would
      give that latent the episode prompt's slot, whose text the video never read in that position;
    * no window covers frame 0, which in training leaves the sample with its dataset's own prompt;
    * the step at frame 0 is one of `skip_prompts`, which training wrote into the sample's prompt without the
      filter the latents' frames pass.
    """
    if leading == "episode_prompt" or not schedule:
        return episode_prompt
    normalized_episode_prompt = _prompt_text.normalize_prompt(episode_prompt)
    for index, (_, _, prompt) in enumerate(schedule):
        if prompt and _prompt_text.normalize_prompt(prompt) == normalized_episode_prompt:
            raise ValueError(
                f"prompt_schedule window {index} ({prompt!r}) is the request's prompt {episode_prompt!r} once case and "
                "punctuation are folded, so a video latent would read the text only the experts read (slot 0)."
            )
    current_step = _frame_prompts(schedule, fps)(0)
    if not current_step:
        raise ValueError(
            "No prompt_schedule window covers frame 0, the current frame: the video latents of the current frame and "
            f"its history have no step to read ({list(schedule)!r})."
        )
    if current_step in frozenset(skip_prompts):
        raise ValueError(
            f"The prompt_schedule step at the current frame, {current_step!r}, is one of the texts training skips."
        )
    return current_step


def latent_prompts_from_schedule(
    schedule: Sequence[PromptWindow],
    episode_prompt: str,
    latent_prompt_frame_offsets: Sequence[Sequence[float]],
    *,
    fps: float,
    skip_prompts: Collection[str],
    leading: VideoLeadingRule = "episode_prompt",
) -> tuple[str, ...]:
    """The prompt each latent reads under a timed plan, by the rule the training loader applies to a step table.

    `schedule` holds windows on the request's clock (the current frame at 0) and `latent_prompt_frame_offsets` the
    offsets (seconds) of the frames each latent reads, from the model config. Offsets and window boundaries round up
    to whole frames at `fps`, the dataset's own (`_frame_prompts`). A frame's prompt is its window's, "" between
    windows, and a prompt in `skip_prompts` (an exact match, as the loader's `_drops_instruction`) is unusable like an
    empty one. Each latent then takes its frames' majority prompt (`majority_latent_prompts`), with the leading
    prompt (`leading_prompt_from_schedule`: `episode_prompt` unless `leading` says the step at the current frame)
    ahead of the first usable one. Without windows every latent reads `episode_prompt`.

    The loader clamps frames to the episode's last, which a live request cannot know, so frames past the last window
    read no prompt here and keep the previous latent's.
    """
    prompt_at = _frame_prompts(schedule, fps)
    frame_prompts_per_latent = [
        [prompt_at(frame) for frame in offsets_in_whole_frames(offsets, fps)] for offsets in latent_prompt_frame_offsets
    ]
    skipped = frozenset(skip_prompts)
    return majority_latent_prompts(
        frame_prompts_per_latent,
        leading_prompt=leading_prompt_from_schedule(
            schedule, episode_prompt, fps=fps, skip_prompts=skip_prompts, leading=leading
        ),
        drops_prompt=lambda prompt: prompt in skipped,
    )


@dataclasses.dataclass(frozen=True)
class ScheduledLatentPrompts:
    """Serving transform: a request's `prompt_schedule` becomes the per-latent prompts (`latent_prompts`) it implies.

    The request's `prompt` is the episode prompt: it stays the sample's prompt, which the packed buffer holds in slot
    0 and the experts read, and a request without a schedule (a failed planner) gives every latent that prompt, as
    a training sample of an unlabeled episode does. `latent_prompts_from_schedule` is the rule, with the model's
    `latent_prompt_frame_offsets`, the dataset's `fps` and the training run's `skip_prompts`.

    A request that already carries packed prompt arrays, as a client that packs its own sends them, is refused: the
    server would replace them with its own and the client's prompts would never be read. The transform also leaves
    `LATENT_PROMPT_PLAN_KEY` for `EchoLatentPromptSlots`, and logs a warning when the schedule ends before it covers the
    last frame any latent reads (`schedule_end_covering_all_frames_s`).

    `leading` is `leading_prompt_from_schedule`'s rule. With `"start_frame_step"` the request's prompt is the one the
    experts read and no latent may read it, so a schedule that would give a latent that text is refused, and the plan
    records the `video_leading_prompt` the leading latents read. `refused_expert_prompts` are texts the experts were
    never trained on as a prompt (a skip list of instructions and the labels of annotations that are not instructions),
    compared case-insensitively since annotation labels are; a request whose prompt is one of them is refused.

    `one_prompt_for_every_latent` is for a model trained with one string for the experts and every latent (the
    now/next prompts): every latent reads the request's prompt, as without a schedule, and a schedule is accepted only
    when it brings no other text, i.e. its windows hold the request's prompt itself or nothing. A schedule that did
    would give later latents text the model never read there, so it is refused rather than followed or ignored.
    """

    latent_prompt_frame_offsets: tuple[tuple[float, ...], ...]
    fps: float
    skip_prompts: tuple[str, ...] = ()
    leading: VideoLeadingRule = "episode_prompt"
    refused_expert_prompts: tuple[str, ...] = ()
    one_prompt_for_every_latent: bool = False

    def __post_init__(self) -> None:
        if not self.fps > 0:
            raise ValueError(f"fps must be positive, got {self.fps}.")
        if not self.latent_prompt_frame_offsets or any(not offsets for offsets in self.latent_prompt_frame_offsets):
            raise ValueError("Every latent must read at least one frame offset.")
        if self.one_prompt_for_every_latent and self.leading != "episode_prompt":
            raise ValueError(
                "one_prompt_for_every_latent has every latent read the request's prompt, so the leading latents "
                f"cannot read the step at the current frame (leading={self.leading!r})."
            )

    def _require_windows_to_repeat_the_prompt(self, windows: Sequence[PromptWindow], episode_prompt: str) -> None:
        """Refuse a schedule with a window of text other than the request's prompt (a blank window is a gap)."""
        different = [
            (index, prompt)
            for index, (_, _, prompt) in enumerate(windows)
            if prompt and prompt != episode_prompt.strip()
        ]
        if different:
            raise ValueError(
                "This server's model reads one prompt in the experts and in every latent, so a prompt_schedule may "
                f"only repeat the request's prompt {episode_prompt!r}; windows with other text: {different}. Send "
                "the one prompt without a schedule."
            )

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "prompt" not in data:
            raise KeyError("Expected key 'prompt' for the scheduled latent prompts.")
        if client_packed := [key for key in CLIENT_PACKED_TEXT_KEYS if key in data]:
            raise ValueError(
                f"This server builds each latent's prompt from the request's 'prompt' and 'prompt_schedule', but the "
                f"request also carries {client_packed}, which a client that packs its own prompts sends."
            )
        data = dict(data)
        raw_schedule = data.pop(PROMPT_SCHEDULE_KEY, None)
        windows = prompt_windows(() if raw_schedule is None else raw_schedule)
        episode_prompt = prompt_to_string(data["prompt"])
        if self.refused_expert_prompts and episode_prompt.strip().lower() in {
            refused.strip().lower() for refused in self.refused_expert_prompts
        }:
            raise ValueError(f"The request's prompt {episode_prompt!r} is a text the experts never trained on.")
        if self.one_prompt_for_every_latent:
            self._require_windows_to_repeat_the_prompt(windows, episode_prompt)
        # Windows that only repeat the prompt change no latent's text, whatever frames they cover.
        scheduled_windows = () if self.one_prompt_for_every_latent else windows
        latent_prompts = latent_prompts_from_schedule(
            scheduled_windows,
            episode_prompt,
            self.latent_prompt_frame_offsets,
            fps=self.fps,
            skip_prompts=self.skip_prompts,
            leading=self.leading,
        )
        last_frame = max(
            max(offsets_in_whole_frames(offsets, self.fps)) for offsets in self.latent_prompt_frame_offsets
        )
        covering_end_s = schedule_end_covering_all_frames_s(self.latent_prompt_frame_offsets, self.fps)
        ends_early = (
            bool(scheduled_windows) and offsets_in_whole_frames((scheduled_windows[-1][1],), self.fps)[0] <= last_frame
        )
        if ends_early:
            logger.warning(
                "The prompt schedule ends at %.2f s, before the %.2f s it must reach to cover the last frame the "
                "latents read (%.2f s): the frames past it read no prompt and keep the previous latent's, where "
                "training reads the episode's last step.",
                windows[-1][1],
                covering_end_s,
                last_frame / self.fps,
            )
        plan = {
            "latent_prompts": list(latent_prompts),
            "schedule_windows": None if raw_schedule is None else len(windows),
            "schedule_end_s": windows[-1][1] if windows else None,
            "schedule_ends_early": ends_early,
            "horizon_s": last_frame / self.fps,
            "min_schedule_end_s": covering_end_s,
        }
        if self.leading == "start_frame_step":
            plan["video_leading_prompt"] = leading_prompt_from_schedule(
                windows, episode_prompt, fps=self.fps, skip_prompts=self.skip_prompts, leading=self.leading
            )
        return {**data, "latent_prompts": latent_prompts, LATENT_PROMPT_PLAN_KEY: plan}
