"""Per-process rolling-fragment sampler state, stored as one durable sidecar per checkpoint step."""

import dataclasses
import hashlib
import hmac
import json
import os

from etils import epath

from optimist_data.rolling_fragments import plan as rolling_fragment_plan

_DATA_STATE_VERSION = 2


@dataclasses.dataclass(frozen=True)
class PreparedProcessState:
    """A prepared sampler snapshot and whether this attempt created its durable sidecar."""

    sampler_state: dict[str, object]
    owns_sidecar: bool


def _payload_checksum(payload: dict[str, object]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _fsync_directory(path: epath.Path) -> None:
    directory_fd = os.open(os.fspath(path), os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def state_path(checkpoint_dir: epath.Path, *, step: int, process_index: int) -> epath.Path:
    if step < 0 or process_index < 0:
        raise ValueError("Checkpoint step and process index must be non-negative.")
    return checkpoint_dir / "rolling_fragment_state" / str(step) / f"process-{process_index:05d}.json"


def process_state_paths(checkpoint_dir: epath.Path, *, process_index: int) -> dict[int, epath.Path]:
    """List published sidecars for one host, excluding partial writes and steps saved only by peers."""
    root = checkpoint_dir / "rolling_fragment_state"
    if not root.exists():
        return {}
    paths = {}
    for directory in root.iterdir():
        step = int(directory.name)
        path = state_path(checkpoint_dir, step=step, process_index=process_index)
        if path.exists():
            paths[step] = path
    return paths


def save_process_state(
    checkpoint_dir: epath.Path,
    *,
    step: int,
    process_index: int,
    plan: rolling_fragment_plan.FragmentEpochPlan | rolling_fragment_plan.HostRuntimeBundle,
    sampler_state: dict[str, object],
) -> PreparedProcessState:
    """Durably write `sampler_state`, a `ReadyPoolSampler.snapshot()` mapping, as `process_index`'s sidecar for `step`.

    An existing sidecar is reused only when byte-identical, in which case `owns_sidecar` is false; any other
    existing sidecar raises `FileExistsError`.
    """
    payload = {
        "version": _DATA_STATE_VERSION,
        "plan_id": plan.plan_id,
        "catalog_id": plan.catalog_id,
        "epoch": plan.epoch,
        "process_index": process_index,
        "sampler": sampler_state,
    }
    payload["sha256"] = _payload_checksum(payload)
    destination = state_path(checkpoint_dir, step=step, process_index=process_index)
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    if destination.exists():
        if destination.read_text() != serialized:
            raise FileExistsError(
                f"Rolling-fragment checkpoint state already exists with different contents: {destination}."
            )
        return PreparedProcessState(sampler_state=sampler_state, owns_sidecar=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.partial"
    is_local = destination.as_uri().startswith("file:")
    try:
        if is_local:
            with temporary.open("w") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
        else:
            temporary.write_text(serialized)
        temporary.replace(destination)
        if is_local:
            _fsync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return PreparedProcessState(sampler_state=sampler_state, owns_sidecar=True)


def delete_process_state(
    checkpoint_dir: epath.Path,
    *,
    step: int,
    process_index: int,
) -> None:
    """Durably delete the sidecar for `process_index` at `step`, raising `FileNotFoundError` if it does not exist."""
    path = state_path(checkpoint_dir, step=step, process_index=process_index)
    if not path.exists():
        raise FileNotFoundError(f"Rolling-fragment checkpoint state does not exist: {path}.")
    is_local = path.as_uri().startswith("file:")
    path.unlink()
    if is_local:
        _fsync_directory(path.parent)


def load_process_state(
    checkpoint_dir: epath.Path,
    *,
    step: int,
    process_index: int,
    plan: rolling_fragment_plan.FragmentEpochPlan | rolling_fragment_plan.HostRuntimeBundle,
) -> dict[str, object]:
    """Load and validate a process state for the exact model-checkpoint plan."""
    payload = _load_process_payload(checkpoint_dir, step=step, process_index=process_index)
    expected = {
        "plan_id": plan.plan_id,
        "catalog_id": plan.catalog_id,
        "epoch": plan.epoch,
        "process_index": process_index,
    }
    path = state_path(checkpoint_dir, step=step, process_index=process_index)
    mismatches = {key: (payload.get(key), value) for key, value in expected.items() if payload.get(key) != value}
    if mismatches:
        raise ValueError(
            f"Rolling-fragment state at {path} does not match the active plan (saved, expected): {mismatches}."
        )
    sampler_state = payload.get("sampler")
    if not isinstance(sampler_state, dict):
        raise ValueError(
            f"Rolling-fragment checkpoint state at {path} has no sampler mapping; its sampler entry is "
            f"{type(sampler_state).__name__}."
        )
    return sampler_state


def load_process_epoch(checkpoint_dir: epath.Path, *, step: int, process_index: int) -> int:
    """Read the checksummed epoch identity before reconstructing its deterministic plan."""
    payload = _load_process_payload(checkpoint_dir, step=step, process_index=process_index)
    epoch = payload.get("epoch")
    if type(epoch) is not int or epoch < 0 or payload.get("process_index") != process_index:
        path = state_path(checkpoint_dir, step=step, process_index=process_index)
        raise ValueError(
            f"Rolling-fragment checkpoint state at {path} has epoch {epoch!r} and process index "
            f"{payload.get('process_index')!r}; expected a non-negative integer epoch and process index "
            f"{process_index}."
        )
    return epoch


def _load_process_payload(checkpoint_dir: epath.Path, *, step: int, process_index: int) -> dict[str, object]:
    path = state_path(checkpoint_dir, step=step, process_index=process_index)
    if not path.exists():
        raise FileNotFoundError(f"Rolling-fragment state is missing for checkpoint step {step}: {path}.")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported rolling-fragment checkpoint state at {path}.")
    checksum = payload.pop("sha256", None)
    if not isinstance(checksum, str) or not hmac.compare_digest(checksum, _payload_checksum(payload)):
        raise ValueError(f"Rolling-fragment checkpoint state checksum mismatch at {path}.")
    if payload.get("version") != _DATA_STATE_VERSION:
        raise ValueError(f"Unsupported rolling-fragment checkpoint state at {path}.")
    return payload
