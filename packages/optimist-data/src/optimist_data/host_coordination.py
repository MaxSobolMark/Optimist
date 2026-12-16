"""Host-side coordination for operations and exact values that must avoid device collectives."""

from collections.abc import Callable
import hashlib
import itertools
import json
import logging
import time

import jax
import jax._src.distributed as _jax_distributed

_DEFAULT_TIMEOUT_MS = 20 * 60 * 1000
_collective_sequence = itertools.count()


def run_coordinated[T](
    stage: str,
    local_operation: Callable[[], T],
    *,
    timeout_ms: int,
) -> T:
    """Run one local operation per process and report its failure to every process.

    Every JAX process must call coordinated stages in the same order and pass the same
    ``stage``. If every local operation succeeds, this returns the result produced on
    the calling process. An ``Exception`` from any local operation causes every process
    to raise ``RuntimeError`` with the originating process and error details.
    """
    if timeout_ms <= 0:
        raise ValueError(f"timeout_ms must be positive, got {timeout_ms}.")

    process_index = jax.process_index()
    if process_index == 0:
        logging.info("%s started.", stage)
    local_start = time.perf_counter()
    local_error: Exception | None = None
    result: T
    try:
        result = local_operation()
    except Exception as error:
        local_error = error
    local_elapsed = time.perf_counter() - local_start
    if process_index == 0:
        logging.info("%s local operation finished in %.3f seconds.", stage, local_elapsed)

    coordination_start = time.perf_counter()
    local_failure = "" if local_error is None else json.dumps([type(local_error).__name__, str(local_error)])
    process_failures = allgather_text(local_failure, stage=f"{stage} failure check", timeout_ms=timeout_ms)
    if process_index == 0:
        logging.info(
            "%s coordinated failure check finished in %.3f seconds.",
            stage,
            time.perf_counter() - coordination_start,
        )
    failure_details = [
        (process_index, *json.loads(process_failure))
        for process_index, process_failure in enumerate(process_failures)
        if process_failure
    ]
    if failure_details:
        formatted_failures = "; ".join(
            f"process {process_index}: {error_type}: {error_message}"
            for process_index, error_type, error_message in failure_details
        )
        coordinated_error = RuntimeError(f"{stage} failed on {formatted_failures}.")
        if local_error is not None:
            raise coordinated_error from local_error
        raise coordinated_error
    return result


def allgather_int(value: int, *, stage: str, timeout_ms: int = _DEFAULT_TIMEOUT_MS) -> tuple[int, ...]:
    """Return one exact integer per JAX process, ordered by process index.

    This host-side path avoids JAX's accelerator-backed ``process_allgather``, which may
    coerce Python integers when 64-bit JAX values are disabled. Every process must call
    these collectives in the same order and pass the same ``stage``.
    """
    return tuple(int(item) for item in allgather_text(str(value), stage=stage, timeout_ms=timeout_ms))


def allgather_text(value: str, *, stage: str, timeout_ms: int) -> tuple[str, ...]:
    """Gather strings through the coordination service and remove them after consumption."""
    if timeout_ms <= 0:
        raise ValueError(f"timeout_ms must be positive, got {timeout_ms}.")

    process_count = jax.process_count()
    if process_count == 1:
        return (value,)

    client = _jax_distributed.global_state.client
    if client is None:
        raise RuntimeError("JAX distributed coordination is not initialized.")

    sequence = next(_collective_sequence)
    stage_digest = hashlib.sha256(stage.encode()).hexdigest()[:12]
    key_prefix = f"optimist_host_allgather_{sequence}_{stage_digest}"
    client.key_value_set(
        f"{key_prefix}/values/{jax.process_index()}",
        value,
    )
    client.wait_at_barrier(
        f"{key_prefix}/ready",
        timeout_ms,
        tuple(range(process_count)),
    )
    gathered = tuple(
        client.blocking_key_value_get(f"{key_prefix}/values/{process_index}", timeout_ms)
        for process_index in range(process_count)
    )
    client.wait_at_barrier(
        f"{key_prefix}/consumed",
        timeout_ms,
        tuple(range(process_count)),
    )
    if jax.process_index() == 0:
        for process_index in range(process_count):
            client.key_value_delete(f"{key_prefix}/values/{process_index}")
    return gathered


def barrier(*, stage: str, timeout_ms: int = _DEFAULT_TIMEOUT_MS) -> None:
    """Wait for every JAX process.

    All processes must call barriers in the same order and pass the same ``stage``.
    Unlike ``jax.experimental.multihost_utils.sync_global_devices``, this barrier uses
    only the distributed coordination service. ``timeout_ms`` must be positive.
    """
    if timeout_ms <= 0:
        raise ValueError(f"timeout_ms must be positive, got {timeout_ms}.")
    process_count = jax.process_count()
    if process_count == 1:
        return

    client = _jax_distributed.global_state.client
    if client is None:
        raise RuntimeError("JAX distributed coordination is not initialized.")

    sequence = next(_collective_sequence)
    stage_digest = hashlib.sha256(stage.encode()).hexdigest()[:12]
    client.wait_at_barrier(
        f"optimist_host_barrier_{sequence}_{stage_digest}",
        timeout_ms,
        tuple(range(process_count)),
    )
