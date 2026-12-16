"""A bucket-backed queue of pre-encoded training batches ("latent bundles") for off-host VAE encoding.

Producers (`scripts/produce_latent_bundles.py`, on any TPU pod or GPU cluster) run the training data
pipeline, the pixel augmentation and the frozen VAE encode, and upload the results; the trainer's
hosts read those bundles instead of running the pipeline and the VAE themselves.

Layout under `root`:

    payload-<host>/<id>.bundle   immutable data
    host-<host>/<id>.ticket     published after the payload, removed on claim
    journal-<host>/             ordered claims retained until a training checkpoint commits

Use a dedicated root and one trainer per queue. Producers count only waiting tickets. A crash
between payload upload and ticket publication can leave an invisible orphan, so retire the root
as a unit after the run. Checkpointed consumers replay outstanding claims in their recorded order.

Bundle format: an 8-byte little-endian header length, a JSON header naming each array's dtype, shape
and byte offset plus free-form metadata, then the raw arrays, each 64-byte aligned. Every array's
leading axis is the sample axis.
"""

import collections
from collections.abc import Iterator, Mapping
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import pathlib
import queue
import re
import threading
import time
from typing import Any, Protocol, runtime_checkable
import uuid

import jax
import ml_dtypes
import numpy as np

_FORMAT_VERSION = 1
_ALIGNMENT = 64
_HEADER_LENGTH_BYTES = 8
_BUNDLE_SUFFIX = ".bundle"
_TICKET_SUFFIX = ".ticket"
_HOST_DIRECTORY = re.compile(r"^host-(\d+)/")
_PRODUCER_ID = re.compile(r"^[A-Za-z0-9_.]+$")
# Resumable GCS uploads send one request per chunk; chunks must be multiples of 256 KiB.
_GCS_CHUNK_GRANULARITY = 256 * 1024
# A trainer host blocked on listing or reading has nothing else to do, and one host giving up ends the whole
# run, so these calls retry transient GCS errors far longer than the client's 120 s default.
_GCS_READ_RETRY_SECONDS = 900.0


@dataclasses.dataclass(frozen=True)
class LatentQueueConfig:
    """The queue a trainer consumes and the producers fill.

    `root` is a `gs://bucket/prefix` or a local directory. `num_consumer_hosts` must equal the
    trainer's JAX process count; producers address bundles to `host-0 .. host-(n-1)`. Producers pause
    while every host already has `max_pending_bundles_per_host` unread bundles. Consumer hosts poll an
    empty prefix with exponential backoff between the two poll intervals.

    A `gs://` root is refused when its bucket has soft delete enabled, because every consumed bundle would stay
    billed for the bucket's retention period. `allow_soft_delete_bucket` accepts that cost for a bucket that must keep
    soft delete for its other contents; it only relaxes this check and does not enter the bundle format or the encoding
    fingerprint, so producers and the trainer of one queue should agree on it, as they do when they share a config.
    """

    root: str
    num_consumer_hosts: int
    steps_per_bundle: int = 32
    max_pending_bundles_per_host: int = 4
    min_poll_seconds: float = 5.0
    max_poll_seconds: float = 30.0
    allow_soft_delete_bucket: bool = False

    def __post_init__(self) -> None:
        if self.num_consumer_hosts <= 0 or self.steps_per_bundle <= 0 or self.max_pending_bundles_per_host <= 0:
            raise ValueError(f"LatentQueueConfig sizes must be positive, got {self}.")
        if not 0 < self.min_poll_seconds <= self.max_poll_seconds:
            raise ValueError(f"LatentQueueConfig poll intervals must satisfy 0 < min <= max, got {self}.")


# =============================================================================
# Bundle format
# =============================================================================


def _dtype_from_name(name: str) -> np.dtype:
    return np.dtype(ml_dtypes.bfloat16) if name == "bfloat16" else np.dtype(name)


def encode_bundle(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> bytes:
    """Serialize `arrays` (sharing a leading sample axis) and JSON-compatible `metadata`."""
    num_samples = {array.shape[0] for array in arrays.values()}
    if len(num_samples) != 1:
        raise ValueError(f"Bundle arrays must share their leading sample axis, got sizes {sorted(num_samples)}.")
    entries = []
    offset = 0
    contiguous = {}
    for name, array in arrays.items():
        contiguous[name] = np.ascontiguousarray(array)
        offset = -(-offset // _ALIGNMENT) * _ALIGNMENT
        entries.append({"name": name, "dtype": array.dtype.name, "shape": list(array.shape), "offset": offset})
        offset += contiguous[name].nbytes
    header = json.dumps(
        {"format_version": _FORMAT_VERSION, "arrays": entries, "metadata": dict(metadata)}, sort_keys=True
    ).encode()
    data_start = -(-(_HEADER_LENGTH_BYTES + len(header)) // _ALIGNMENT) * _ALIGNMENT
    buffer = bytearray(data_start + offset)
    buffer[:_HEADER_LENGTH_BYTES] = len(header).to_bytes(_HEADER_LENGTH_BYTES, "little")
    buffer[_HEADER_LENGTH_BYTES : _HEADER_LENGTH_BYTES + len(header)] = header
    for entry in entries:
        array_bytes = contiguous[entry["name"]].tobytes()
        start = data_start + entry["offset"]
        buffer[start : start + len(array_bytes)] = array_bytes
    return bytes(buffer)


def decode_bundle(data: bytes) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Inverse of `encode_bundle`. The returned arrays are read-only views into `data`."""
    header_length = int.from_bytes(data[:_HEADER_LENGTH_BYTES], "little")
    header = json.loads(data[_HEADER_LENGTH_BYTES : _HEADER_LENGTH_BYTES + header_length])
    if header["format_version"] != _FORMAT_VERSION:
        raise ValueError(f"Unsupported latent bundle format version {header['format_version']}.")
    data_start = -(-(_HEADER_LENGTH_BYTES + header_length) // _ALIGNMENT) * _ALIGNMENT
    arrays = {}
    for entry in header["arrays"]:
        dtype = _dtype_from_name(entry["dtype"])
        count = int(np.prod(entry["shape"], dtype=np.int64))
        arrays[entry["name"]] = np.frombuffer(
            data, dtype=dtype, count=count, offset=data_start + entry["offset"]
        ).reshape(entry["shape"])
    return arrays, header["metadata"]


def validate_state_history(arrays: Mapping[str, np.ndarray], contract: Mapping[str, Any], *, source: str) -> None:
    """Validate the same lag layout at producer input and after the trainer decodes each bundle."""
    num_lags = len(contract["lag_seconds"])
    history = arrays["state_history"]
    expected = (num_lags, contract["state_dim"])
    if history.shape[1:] != expected:
        raise ValueError(
            f"{source} state_history rows have shape {history.shape[1:]}, but the contract needs {expected}."
        )
    pad_key = contract["is_pad_key"]
    if pad_key not in arrays:
        raise ValueError(f"{source} {pad_key} is missing although the state-history contract names it as the pad mask.")
    pad_mask = arrays[pad_key]
    if pad_mask.dtype != np.bool_ or pad_mask.shape != history.shape[:2]:
        raise ValueError(
            f"{source} {pad_key} must be a bool array with {history.shape[0]} rows of shape {(num_lags,)}, "
            f"got {pad_mask.dtype} of shape {pad_mask.shape}."
        )


# =============================================================================
# Storage
# =============================================================================


@runtime_checkable
class BundleStorage(Protocol):
    """Object storage addressed by names relative to the queue root."""

    def list_names(self, prefix: str) -> list[str]: ...

    def write(self, name: str, data: bytes) -> None: ...

    def read(self, name: str) -> bytes: ...

    def delete(self, name: str) -> None: ...


class GcsBundleStorage:
    """`gs://bucket/prefix` storage; each `list_names`, `write`, `read` and `delete` is one billed GCS request.

    The bucket must have soft delete disabled: the queue deletes every bundle once it is consumed, and a
    soft-deleted bundle stays billed for the whole retention period (7 days by default), which for a queue
    streaming tens of terabytes a day costs far more than the bundles that are live at any moment.
    `allow_soft_delete_bucket` accepts a bucket with soft delete, logging its retention period instead of raising,
    for a bucket whose other contents need soft delete.
    """

    def __init__(self, root: str, *, allow_soft_delete_bucket: bool = False) -> None:
        from google.cloud import storage
        from google.cloud.storage import retry as storage_retry

        bucket_name, _, prefix = root.removeprefix("gs://").partition("/")
        if not bucket_name or not prefix:
            raise ValueError(f"Latent queue root must be gs://bucket/prefix, got {root!r}.")
        self._bucket = storage.Client().get_bucket(bucket_name)
        soft_delete_retention_seconds = self._bucket.soft_delete_policy.retention_duration_seconds
        if soft_delete_retention_seconds:
            if not allow_soft_delete_bucket:
                raise ValueError(
                    f"Latent queue bucket gs://{bucket_name} keeps deleted objects for {soft_delete_retention_seconds}"
                    " s (soft delete), so every consumed bundle would stay billed that long. Disable it with"
                    f" `gcloud storage buckets update gs://{bucket_name} --clear-soft-delete`, or accept the cost"
                    " with `LatentQueueConfig.allow_soft_delete_bucket`."
                )
            logging.warning(
                "Latent queue bucket gs://%s keeps deleted objects for %s s (soft delete); every consumed bundle stays"
                " billed that long.",
                bucket_name,
                soft_delete_retention_seconds,
            )
        self._prefix = prefix.rstrip("/") + "/"
        self._read_retry = storage_retry.DEFAULT_RETRY.with_timeout(_GCS_READ_RETRY_SECONDS)

    def list_names(self, prefix: str) -> list[str]:
        blobs = self._bucket.list_blobs(prefix=self._prefix + prefix, retry=self._read_retry)
        return sorted(blob.name.removeprefix(self._prefix) for blob in blobs)

    def write(self, name: str, data: bytes) -> None:
        blob = self._bucket.blob(self._prefix + name)
        # Size the resumable-upload chunk to the whole object so the upload is one data request.
        blob.chunk_size = max(1, -(-len(data) // _GCS_CHUNK_GRANULARITY)) * _GCS_CHUNK_GRANULARITY
        blob.upload_from_string(data, content_type="application/octet-stream", if_generation_match=0)

    def read(self, name: str) -> bytes:
        return self._bucket.blob(self._prefix + name).download_as_bytes(retry=self._read_retry)

    def delete(self, name: str) -> None:
        from google.api_core.exceptions import NotFound

        # Recovery can repeat a delete after the service committed it but the client lost the reply.
        with contextlib.suppress(NotFound):
            self._bucket.blob(self._prefix + name).delete()


class LocalBundleStorage:
    """Atomic create-only publication on a local or shared filesystem."""

    def __init__(self, root: str) -> None:
        self._root = pathlib.Path(root)

    def list_names(self, prefix: str) -> list[str]:
        return sorted(
            path.relative_to(self._root).as_posix()
            for path in self._root.glob(f"{prefix}*" if "/" in prefix else f"{prefix}*/*")
            if not path.name.startswith(".")
        )

    def write(self, name: str, data: bytes) -> None:
        path = self._root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".tmp-{uuid.uuid4().hex}")
        try:
            with temporary.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        self._sync(path.parent)

    @staticmethod
    def _sync(directory: pathlib.Path) -> None:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def read(self, name: str) -> bytes:
        return (self._root / name).read_bytes()

    def delete(self, name: str) -> None:
        path = self._root / name
        if path.exists():
            path.unlink(missing_ok=True)
            self._sync(path.parent)


class KeepingBundleStorage:
    """`storage` with deletion turned off, for a fixed bundle set that is read again on every start, such as the
    held-out batches of `TrainConfig.heldout_loss_queue`."""

    def __init__(self, storage: BundleStorage) -> None:
        self._storage = storage

    def list_names(self, prefix: str) -> list[str]:
        return self._storage.list_names(prefix)

    def write(self, name: str, data: bytes) -> None:
        raise RuntimeError("A kept bundle set is read-only.")

    def read(self, name: str) -> bytes:
        return self._storage.read(name)

    def delete(self, name: str) -> None:
        del name


def open_storage(config: LatentQueueConfig) -> BundleStorage:
    if config.root.startswith("gs://"):
        return GcsBundleStorage(config.root, allow_soft_delete_bucket=config.allow_soft_delete_bucket)
    return LocalBundleStorage(config.root)


def _host_prefix(host_index: int) -> str:
    return f"host-{host_index:05d}/"


def payload_name(ticket: str) -> str:
    """Resolve a producer ticket to its immutable payload."""
    if not re.fullmatch(r"host-\d+/[A-Za-z0-9_.-]+-[a-f0-9]{64}\.ticket", ticket):
        raise ValueError(f"Invalid latent queue ticket {ticket!r}.")
    return "payload-" + ticket.removeprefix("host-").removesuffix(_TICKET_SUFFIX) + _BUNDLE_SUFFIX


def _consumer_host_of(name: str) -> int:
    match = _HOST_DIRECTORY.match(name)
    if match is None:
        raise ValueError(f"Latent bundle name {name!r} is not under a host-<index>/ prefix.")
    return int(match.group(1))


# =============================================================================
# Producer side
# =============================================================================


class LatentBundleWriter:
    """Upload to the least loaded trainer host, or to one assigned host for a bounded prefill.

    Lists the whole queue once per upload (one request that also sees other producers' bundles) and
    waits while every host is at `max_pending_bundles_per_host`. Ties between equally loaded hosts
    break by a per-producer hash of the host index, so producers that list the same queue at the
    same moment spread over different hosts instead of all picking the lowest index. Concurrent
    producers can overshoot the bound by at most one bundle each. For a bounded prefill, each
    producer owns its target exclusively, starting empty and finishing before training starts.
    """

    def __init__(
        self,
        config: LatentQueueConfig,
        producer_id: str,
        *,
        storage: BundleStorage | None = None,
        target_host: int | None = None,
    ) -> None:
        if _PRODUCER_ID.match(producer_id) is None:
            raise ValueError(f"producer_id must match {_PRODUCER_ID.pattern}, got {producer_id!r}.")
        if target_host is not None and (
            isinstance(target_host, bool)
            or not isinstance(target_host, int)
            or not 0 <= target_host < config.num_consumer_hosts
        ):
            raise ValueError(
                f"target_host must be an integer in [0, {config.num_consumer_hosts}), got {target_host!r}."
            )
        self._config = config
        self._producer_id = producer_id
        self._target_host = target_host
        self._storage = storage if storage is not None else open_storage(config)
        self._sequence = 0
        self._tie_break_rank = {
            host: hashlib.sha256(f"{producer_id}/{host}".encode()).digest() for host in range(config.num_consumer_hosts)
        }

    def _pending_by_host(self) -> collections.Counter[int]:
        pending = collections.Counter(dict.fromkeys(range(self._config.num_consumer_hosts), 0))
        for name in self._storage.list_names("host-"):
            if name.endswith(_BUNDLE_SUFFIX):
                raise ValueError("Cannot publish into a legacy latent queue. Use a fresh queue root.")
            if name.endswith(_TICKET_SUFFIX):
                pending[_consumer_host_of(name)] += 1
        return pending

    def write(self, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> str:
        """Upload one bundle once some host has room; return its name."""
        data = encode_bundle(arrays, {**metadata, "producer_id": self._producer_id})
        num_waits = 0
        while True:
            pending = self._pending_by_host()
            target_host = self._target_host
            if target_host is None:
                target_host = min(
                    range(self._config.num_consumer_hosts), key=lambda host: (pending[host], self._tie_break_rank[host])
                )
            elif pending[target_host] != self._sequence:
                raise ValueError(f"Host {target_host} needs a fresh queue and one exclusive producer for prefill.")
            if pending[target_host] < self._config.max_pending_bundles_per_host:
                break
            if self._target_host is not None:
                raise ValueError(f"Prefill would exceed queue capacity for host {target_host}.")
            if num_waits % 10 == 0:
                logging.info(
                    "Latent queue full (%d bundles on every host); waiting for the trainer.",
                    self._config.max_pending_bundles_per_host,
                )
            num_waits += 1
            time.sleep(self._config.max_poll_seconds)
        created_ns = time.time_ns()
        name = (
            f"{_host_prefix(target_host)}{created_ns:020d}-{self._producer_id}-{self._sequence:08d}-"
            f"{uuid.uuid4().hex}-{hashlib.sha256(data).hexdigest()}{_TICKET_SUFFIX}"
        )
        self._storage.write(payload_name(name), data)
        self._storage.write(name, b"")
        self._sequence += 1
        return name


# =============================================================================
# Trainer side
# =============================================================================


class _ClaimJournal:
    """One writer per trainer host. The Orbax cursor, never the fetch thread, authorizes reclamation."""

    def __init__(
        self,
        storage: BundleStorage,
        config: LatentQueueConfig,
        host: int,
        fingerprint: str,
        batch_size: int,
        cursor: Mapping[str, Any] | None,
        *,
        recover_initial: bool,
    ) -> None:
        self.storage = storage
        self.prefix = f"journal-{host:05d}/"
        self.host = host
        identity = [config.root, host, config.num_consumer_hosts, fingerprint, batch_size]
        self.identity = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        names = storage.list_names(self.prefix)
        tickets = set(storage.list_names(_host_prefix(host)))
        if any(name.endswith(_BUNDLE_SUFFIX) for name in tickets):
            raise ValueError("Checkpointed training requires a fresh ticket queue, not legacy loose bundles.")
        session_file = self.prefix + "session.json"
        if session_file not in names:
            if names or cursor is not None or recover_initial:
                raise ValueError(f"Missing latent queue journal session for host {host}.")
            self.session = uuid.uuid4().hex
            storage.write(session_file, json.dumps([self.identity, self.session]).encode())
        else:
            if cursor is None and not recover_initial:
                raise ValueError("Existing latent queue journal. Resume the run or choose a fresh queue root.")
            session = json.loads(storage.read(session_file))
            if (
                not isinstance(session, list)
                or len(session) != 2
                or not isinstance(session[1], str)
                or not re.fullmatch(r"[0-9a-f]{32}", session[1])
            ):
                raise ValueError(f"Invalid latent queue journal session for host {host}.")
            saved_identity, self.session = session
            if self.identity != saved_identity:
                raise ValueError("Latent queue journal identity changed.")
        self.claims: dict[int, str] = {}
        self.commits: set[str] = set()
        for name in names:
            if name == session_file:
                continue
            if name.endswith(".commit"):
                self.commits.add(name)
            elif re.fullmatch(r"[0-9]{20}\.claim", name.removeprefix(self.prefix)):
                sequence = int(name.removeprefix(self.prefix).removesuffix(".claim"))
                ticket = storage.read(name).decode()
                payload_name(ticket)
                if not ticket.startswith(_host_prefix(host)) or ticket in self.claims.values():
                    raise ValueError(f"Invalid latent queue claim {name}.")
                self.claims[sequence] = ticket
            else:
                raise ValueError(f"Unknown latent queue journal entry {name}.")

        self.sequence, self.offset = (0, 0) if cursor is None else self._position(cursor)
        if self.commits and (cursor is None or max(self.commits) > self._marker(self.sequence, self.offset)):
            raise ValueError("A later latent queue position is already committed. Resume the latest checkpoint.")
        self.replay: list[str] = []
        payloads = set(storage.list_names(f"payload-{host:05d}/")) if self.claims else set()
        for sequence, ticket in sorted(self.claims.items()):
            if sequence >= self.sequence:
                if sequence != self.sequence + len(self.replay):
                    raise ValueError("Missing latent queue claim in the replay sequence.")
                if payload_name(ticket) not in payloads:
                    raise ValueError(f"Missing retained latent queue payload for {ticket}.")
                self.replay.append(ticket)
        # A crash can leave the ticket published after a durable claim. Opening the journal must
        # remain read-only until every trainer host has validated its own recovery state.
        self._interrupted = tickets.intersection(self.claims.values())

    def _position(self, cursor: Mapping[str, Any]) -> tuple[int, int]:
        if (
            cursor.get("version") != 1
            or cursor.get("host") != self.host
            or cursor.get("identity") != self.identity
            or cursor.get("session") != self.session
        ):
            raise ValueError("Latent queue cursor does not match this host, session or encoding.")
        sequence, offset = cursor["sequence"], cursor["offset"]
        if type(sequence) is not int or sequence < 0 or type(offset) is not int or offset < 0:
            raise ValueError("Invalid latent queue cursor position.")
        if (offset or cursor["bundle"] is not None) and (
            sequence not in self.claims or self.claims[sequence] != cursor["bundle"]
        ):
            raise ValueError("The checkpoint's active latent bundle claim is missing or has changed.")
        return sequence, offset

    def _marker(self, sequence: int, offset: int) -> str:
        return f"{self.prefix}{sequence:020d}-{offset:020d}.commit"

    def _finish_interrupted_claim(self, ticket: str) -> None:
        if ticket in self._interrupted:
            self.storage.delete(ticket)
            self._interrupted.remove(ticket)

    def claim(self, ticket: str, steps: int) -> int:
        if self.offset >= steps:
            raise ValueError("Latent queue cursor exceeds the available steps in the bundle.")
        if self.sequence in self.claims:
            if self.claims[self.sequence] != ticket:
                raise RuntimeError("Latent queue replay order changed.")
            self._finish_interrupted_claim(ticket)
        else:
            self.storage.write(f"{self.prefix}{self.sequence:020d}.claim", ticket.encode())
            self.claims[self.sequence] = ticket
            self.storage.delete(ticket)
        return self.offset

    def acknowledge(self, *, last: bool) -> None:
        if last:
            self.sequence += 1
            self.offset = 0
        else:
            self.offset += 1

    def cursor(self) -> dict[str, Any]:
        return {
            "version": 1,
            "host": self.host,
            "identity": self.identity,
            "session": self.session,
            "sequence": self.sequence,
            "offset": self.offset,
            "bundle": self.claims.get(self.sequence),
        }

    def commit(self, cursor: Mapping[str, Any]) -> None:
        sequence, offset = self._position(cursor)
        marker = self._marker(sequence, offset)
        if (sequence, offset) > (self.sequence, self.offset) or (self.commits and marker < max(self.commits)):
            raise ValueError("Latent queue commit outside the acknowledged range.")
        # Write a durable lower bound before any destructive operation. A crash can leave redundant markers or
        # a claim with its payload already deleted. Repeating cleanup from the latest checkpoint handles both.
        if marker not in self.commits:
            self.storage.write(marker, b"")
            self.commits.add(marker)
        for index in sorted(self.claims):
            if index >= sequence:
                break
            self._finish_interrupted_claim(self.claims[index])
            self.storage.delete(payload_name(self.claims[index]))
            self.storage.delete(f"{self.prefix}{index:020d}.claim")
            del self.claims[index]
        for old in self.commits - {marker}:
            self.storage.delete(old)
            self.commits.remove(old)


class LatentQueueDataLoader:
    """Yield one trainer host's batches with one bundle of background prefetch.

    Durable trainers retain claimed payloads until their model checkpoint commits. A trainer without
    checkpointing deletes a bundle on its last batch acknowledgement. Held-out storage never deletes.
    """

    def __init__(
        self,
        config: LatentQueueConfig,
        data_config: Any,
        *,
        sharding: jax.sharding.Sharding,
        local_batch_size: int,
        encoding_fingerprint: str,
        storage: BundleStorage | None = None,
        host_index: int | None = None,
        state_history_contract: Mapping[str, object] | None = None,
        normalization_scheme: str = "zscore",
        durable: bool = False,
        resume_cursor: Mapping[str, Any] | None = None,
        recover_initial: bool = False,
    ) -> None:
        self._host_index = jax.process_index() if host_index is None else host_index
        if host_index is None and config.num_consumer_hosts != jax.process_count():
            raise ValueError(
                f"Latent queue expects {config.num_consumer_hosts} trainer hosts, but this run has "
                f"{jax.process_count()} JAX processes."
            )
        self._config = config
        self._data_config = data_config
        self._sharding = sharding
        self._local_batch_size = local_batch_size
        self._encoding_fingerprint = encoding_fingerprint
        # Compared against the metadata that went through a JSON round trip, so it is canonicalized the same way.
        self._state_history_contract: dict[str, Any] | None = (
            None if state_history_contract is None else json.loads(json.dumps(dict(state_history_contract)))
        )
        self._normalization_scheme = normalization_scheme
        self._storage = storage if storage is not None else open_storage(config)
        if not durable and (resume_cursor is not None or recover_initial):
            raise ValueError("Latent queue recovery requires durable training.")
        if recover_initial and resume_cursor is not None:
            raise ValueError("Initial queue recovery cannot also restore a checkpoint cursor.")
        self.durable = durable
        self._journal = (
            _ClaimJournal(
                self._storage,
                config,
                self._host_index,
                encoding_fingerprint,
                local_batch_size,
                resume_cursor,
                recover_initial=recover_initial,
            )
            if durable
            else None
        )
        self._ready: queue.Queue[tuple[str, dict[str, np.ndarray], int]] = queue.Queue(maxsize=1)
        replay = [] if self._journal is None else self._journal.replay
        read_names = set() if self._journal is None else set(self._journal.claims.values())
        if recover_initial and replay:
            # Verify the first retained batch inside the coordinated open. Reuse it for the
            # first update, and stream the remaining claims in order through normal prefetch.
            self._ready.put(self._read_bundle(replay[0]))
            replay = replay[1:]
        self._fetch_error: BaseException | None = None
        self._stop = threading.Event()
        self._deleter = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._pending_deletions: collections.deque[concurrent.futures.Future[None]] = collections.deque()
        self._unacknowledged: tuple[str, bool] | None = None
        self._fetcher = threading.Thread(
            target=self._fetch_forever, args=(replay, read_names), name="latent-queue-fetch", daemon=True
        )
        self._fetcher.start()

    def data_config(self) -> Any:
        return self._data_config

    def checkpoint_cursor(self) -> dict[str, Any]:
        """Capture acknowledged progress, excluding prefetched and outstanding batches."""
        if self._journal is None:
            raise RuntimeError("This latent queue loader does not checkpoint its cursor.")
        return self._journal.cursor()

    def commit_checkpoint(self, cursor: Mapping[str, Any]) -> None:
        """Release whole bundles through a cursor after every host confirms the saved checkpoint."""
        if self._journal is None:
            raise RuntimeError("This latent queue loader does not checkpoint its cursor.")
        self._journal.commit(cursor)

    @property
    def dataset_size(self) -> int | None:
        return None

    def _validated(self, name: str, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> int:
        """Check a decoded bundle against this trainer and return its number of steps."""
        if metadata["encoding_fingerprint"] != self._encoding_fingerprint:
            raise ValueError(
                f"Latent bundle {name} was encoded for {metadata['encoding_fingerprint']!r}, but this trainer "
                f"expects {self._encoding_fingerprint!r}; the producer runs a different model or data config."
            )
        if metadata["samples_per_step"] != self._local_batch_size:
            raise ValueError(
                f"Latent bundle {name} holds {metadata['samples_per_step']} samples per step, but each trainer "
                f"host consumes {self._local_batch_size}."
            )
        bundle_scheme = metadata.get("normalization_scheme", "zscore")
        if bundle_scheme != self._normalization_scheme:
            raise ValueError(
                f"Latent bundle {name} was built with {bundle_scheme!r} action normalization, but this trainer "
                f"normalizes with {self._normalization_scheme!r}; the producer runs a different normalization_scheme."
            )
        bundle_contract = metadata.get("state_history_contract")
        if bundle_contract != self._state_history_contract:
            raise ValueError(
                f"Latent bundle {name} carries state-history contract {bundle_contract!r}, but this trainer expects "
                f"{self._state_history_contract!r}; the producer runs a different proprio configuration."
            )
        num_steps = int(metadata["num_steps"])
        if num_steps < 1:
            raise ValueError(f"Latent bundle {name} has no steps.")
        for key, array in arrays.items():
            if array.shape[0] != num_steps * self._local_batch_size:
                raise ValueError(
                    f"Latent bundle {name} array {key!r} has {array.shape[0]} samples; its {num_steps} steps of "
                    f"{self._local_batch_size} need {num_steps * self._local_batch_size}."
                )
        if self._state_history_contract is not None:
            if "state_history" not in arrays:
                raise ValueError(f"Latent bundle {name} declares a state-history contract but has no state_history.")
            validate_state_history(arrays, self._state_history_contract, source=f"Latent bundle {name}")
        return num_steps

    def _read_bundle(self, name: str) -> tuple[str, dict[str, np.ndarray], int]:
        if name.endswith(_TICKET_SUFFIX):
            data = self._storage.read(payload_name(name))
            if not name.endswith(f"-{hashlib.sha256(data).hexdigest()}{_TICKET_SUFFIX}"):
                raise ValueError(f"Latent bundle checksum mismatch for {name}.")
        elif self._journal is None and name.endswith(_BUNDLE_SUFFIX):
            data = self._storage.read(name)
        else:
            raise ValueError(f"Unsupported queue entry {name}.")
        arrays, metadata = decode_bundle(data)
        return name, arrays, self._validated(name, arrays, metadata)

    def _fetch_forever(self, replay: list[str], read_names: set[str]) -> None:
        poll_seconds = self._config.min_poll_seconds
        try:
            if self._journal is None and self._storage.list_names(f"journal-{self._host_index:05d}/"):
                raise ValueError("A non-checkpointed loader cannot consume a durable queue.")
            while not self._stop.is_set():
                unread = replay or [
                    name for name in self._storage.list_names(_host_prefix(self._host_index)) if name not in read_names
                ]
                replay = []
                if not unread:
                    self._stop.wait(poll_seconds)
                    poll_seconds = min(2 * poll_seconds, self._config.max_poll_seconds)
                    continue
                poll_seconds = self._config.min_poll_seconds
                for name in unread:
                    bundle = self._read_bundle(name)
                    read_names.add(name)
                    while not self._stop.is_set():
                        try:
                            self._ready.put(bundle, timeout=1.0)
                            break
                        except queue.Full:
                            continue
                    if self._stop.is_set():
                        return
        except BaseException as error:
            # Surfaced by `__iter__`, which is where the trainer can act on it.
            self._fetch_error = error

    def _next_bundle(self) -> tuple[str, dict[str, np.ndarray], int]:
        # An empty remote queue is normal during compilation or when the last bundle is already prefetched.
        started = last_warning = time.monotonic()
        while True:
            if self._fetch_error is not None:
                raise RuntimeError("Latent bundle fetching failed.") from self._fetch_error
            try:
                return self._ready.get(timeout=1.0)
            except queue.Empty:
                now = time.monotonic()
                if now - last_warning >= 60.0:
                    logging.warning(
                        "Host %d has waited %.0f s for a latent bundle. Check producer progress.",
                        self._host_index,
                        now - started,
                    )
                    last_warning = now

    def __iter__(self) -> Iterator[dict[str, jax.Array]]:
        while True:
            if self._unacknowledged is not None:
                raise RuntimeError("A latent batch was requested before the previous batch was acknowledged.")
            name, arrays, num_steps = self._next_bundle()
            first_step = 0 if self._journal is None else self._journal.claim(name, num_steps)
            for step in range(first_step, num_steps):
                if self._unacknowledged is not None:
                    raise RuntimeError("A latent batch was requested before the previous batch was acknowledged.")
                rows = slice(step * self._local_batch_size, (step + 1) * self._local_batch_size)
                local_batch = {key: array[rows] for key, array in arrays.items()}
                self._unacknowledged = (name, step == num_steps - 1)
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), local_batch)

    def acknowledge_consumed_batch(self) -> None:
        """Advance the trainer position. Only non-checkpointed readers retire bundles immediately."""
        if self._unacknowledged is None:
            return
        name, is_last_batch = self._unacknowledged
        self._unacknowledged = None
        if self._journal is not None:
            self._journal.acknowledge(last=is_last_batch)
        elif is_last_batch:
            # The single worker finishes in submission order. Never discard a future without inspecting its result.
            while self._pending_deletions and self._pending_deletions[0].done():
                self._pending_deletions.popleft().result()
            self._pending_deletions.append(self._deleter.submit(self._delete_bundle, name))

    def _delete_bundle(self, name: str) -> None:
        self._storage.delete(name)
        if name.endswith(_TICKET_SUFFIX):
            self._storage.delete(payload_name(name))

    def close(self) -> None:
        self._stop.set()
        self._fetcher.join(timeout=60.0)
        self._deleter.shutdown()
        for future in self._pending_deletions:
            future.result()
