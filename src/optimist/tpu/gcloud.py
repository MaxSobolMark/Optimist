"""Low-level gcloud command wrappers for TPU operations."""

import getpass
import json
import logging
from pathlib import Path
import shlex
import subprocess
import time

logger = logging.getLogger(__name__)

# Access scopes requested for every pod this launcher creates. Scopes are fixed at
# creation and cannot be widened afterwards, and a pod without storage write cannot
# write checkpoints (orbax/tensorstore authenticate as the VM's service account) or
# publish a cached venv artifact -- failures that only surface deep into a training
# run. `cloud-platform` defers the actual authorization to the service account's IAM
# roles, which is where it belongs.
DEFAULT_SCOPES = "https://www.googleapis.com/auth/cloud-platform"

# Synthetic states layered onto the API's own vocabulary, covering the cases where the
# describe does not return one. They must stay distinct: NOT_FOUND is actionable (the
# pod is genuinely gone), while UNKNOWN means the question could not be asked and no
# action is safe. Collapsing them -- as a bare `None` return does -- makes an expired
# credential indistinguishable from a deleted pod.
TPU_STATE_NOT_FOUND = "NOT_FOUND"
TPU_STATE_UNKNOWN = "UNKNOWN"

# Substrings gcloud uses to report a missing resource, matched case-insensitively. ONLY
# these promote a failed describe to NOT_FOUND; every other failure (expired
# credentials, a network partition, an API-side quota error) stays UNKNOWN, because
# acting on "the pod is gone" when the truth is "I could not ask" destroys live capacity.
_NOT_FOUND_MARKERS = ("not_found", "was not found", "does not exist", "no longer exists")


def run_gcloud(
    args: list[str],
    *,
    project: str,
    check: bool = True,
    capture_output: bool = True,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a gcloud command.

    Args:
        args: Arguments to pass to gcloud
        project: GCP project ID
        check: Whether to raise on non-zero exit code
        capture_output: Whether to capture stdout/stderr
        timeout: Timeout in seconds (None for no timeout)

    Returns:
        CompletedProcess with stdout/stderr as strings

    Raises:
        subprocess.TimeoutExpired: If timeout is reached
    """
    cmd = ["gcloud", "--project", project, *args]
    logger.debug("Running: %s", " ".join(cmd))

    try:
        return subprocess.run(
            cmd,
            check=check,
            capture_output=capture_output,
            text=True,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as error:
        # `str(CalledProcessError)` reports only the argv and the exit status, so with
        # captured output a failure surfaces as an unactionable "returned non-zero exit
        # status 1" and the real cause (quota exhaustion, a bad flag, a permission
        # error) is discarded. gcloud writes that diagnosis to stderr, so log it before
        # re-raising.
        if error.stderr:
            logger.error("gcloud failed: %s\n%s", " ".join(cmd), error.stderr.strip())
        raise


def list_tpus(zone: str, project: str) -> list[dict]:
    """List TPU VMs in a zone.

    Args:
        zone: GCP zone, or ``-`` for every zone of the project
        project: GCP project ID

    Returns:
        List of TPU VM dictionaries
    """
    result = run_gcloud(
        ["compute", "tpus", "tpu-vm", "list", "--zone", zone, "--format=json"],
        project=project,
    )
    if not result.stdout.strip():
        return []
    return json.loads(result.stdout)


def list_queued_resources(
    zone: str,
    project: str,
    filter_expr: str | None = None,
) -> list[dict]:
    """List queued TPU resources in a zone.

    Args:
        zone: GCP zone, or ``-`` for every zone of the project
        project: GCP project ID
        filter_expr: Optional filter expression

    Returns:
        List of queued resource dictionaries
    """
    args = ["compute", "tpus", "queued-resources", "list", "--zone", zone, "--format=json"]
    if filter_expr:
        args.extend(["--filter", filter_expr])

    result = run_gcloud(args, project=project)
    if not result.stdout.strip():
        return []
    return json.loads(result.stdout)


def describe_tpu(name: str, zone: str, project: str) -> dict | None:
    """Get TPU VM details.

    Args:
        name: TPU VM name
        zone: GCP zone
        project: GCP project ID

    Returns:
        TPU VM dictionary, or None if not found
    """
    result = run_gcloud(
        ["compute", "tpus", "tpu-vm", "describe", name, "--zone", zone, "--format=json"],
        project=project,
        check=False,
    )
    if result.returncode != 0:
        return None
    return json.loads(result.stdout)


def describe_queued_resource(name: str, zone: str, project: str) -> dict | None:
    """Get queued resource details.

    Args:
        name: Queued resource name
        zone: GCP zone
        project: GCP project ID

    Returns:
        Queued resource dictionary, or None if not found
    """
    result = run_gcloud(
        ["compute", "tpus", "queued-resources", "describe", name, "--zone", zone, "--format=json"],
        project=project,
        check=False,
    )
    if result.returncode != 0:
        return None
    return json.loads(result.stdout)


def classify_tpu_describe_result(returncode: int, stdout: str, stderr: str) -> str:
    """Map a `tpu-vm describe` result onto a state, without conflating failure modes.

    Split out from `get_tpu_state` as a pure function because the distinction it draws
    is the one every destructive decision rests on, and it must be testable without a
    live project.

    A zero exit yields whatever state the API reported; an empty report is UNKNOWN
    rather than a guess. A non-zero exit is NOT_FOUND only when gcloud says so
    explicitly, and UNKNOWN otherwise -- the conservative direction, since UNKNOWN
    forbids action while NOT_FOUND permits it.
    """
    if returncode == 0:
        return stdout.strip() or TPU_STATE_UNKNOWN
    lowered = (stderr or "").lower()
    if any(marker in lowered for marker in _NOT_FOUND_MARKERS):
        return TPU_STATE_NOT_FOUND
    return TPU_STATE_UNKNOWN


def get_tpu_state(name: str, zone: str, project: str) -> str:
    """Get the state of a TPU VM.

    Args:
        name: TPU VM name
        zone: GCP zone
        project: GCP project ID

    Returns:
        The API's state string (e.g. "READY", "PREEMPTED"), or one of the synthetic
        `TPU_STATE_NOT_FOUND` / `TPU_STATE_UNKNOWN`. Never None: a caller that cannot
        tell "gone" from "unreachable" will eventually act on the wrong one.
    """
    result = run_gcloud(
        ["compute", "tpus", "tpu-vm", "describe", name, "--zone", zone, "--format=value(state)"],
        project=project,
        check=False,
    )
    state = classify_tpu_describe_result(result.returncode, result.stdout, result.stderr)
    if state == TPU_STATE_UNKNOWN and result.returncode != 0:
        logger.warning(
            "Could not determine state of TPU %s: %s",
            name,
            (result.stderr or "").strip() or "gcloud failed with no stderr",
        )
    return state


# Fields the TPU API uses to report preemptible/spot capacity. Both are queried because
# the vocabulary differs across API versions and across creation paths. An empty or
# unrecognized read maps to None -- "could not determine" -- and callers refuse to act on
# None, so naming the wrong field fails closed rather than authorizing a deletion.
#
# Observed on the live fleet (us-east1-d / europe-west4-b / us-central2-b, 2026-08-12):
# a spot node reports `schedulingConfig: {spot: true}` and `preemptible` is absent, while
# a RESERVED node reports an entirely empty schedulingConfig -- it says "not spot" by
# omitting the field, never by sending false. So the empty read is load-bearing and must
# keep mapping to None: it is reached both by a reserved pod and by a failed call, and
# only the caller's other evidence separates them.
#
# The node is deliberately the authority rather than the queued resource that created it:
# the queued resource reports `spot: {}`, an empty object carrying no boolean at all.
_PREEMPTIBLE_FORMAT = "value(schedulingConfig.preemptible,schedulingConfig.spot)"


def parse_preemptible_output(stdout: str) -> bool | None:
    """Read a preemptibility answer out of the describe output, or None if there isn't one.

    A single "True" from either field is enough to call the pod spot; only an explicit
    "False" with no "True" answers the other way. Anything else -- blank output, an
    unset field, a value neither true nor false -- is an absence of information, kept
    distinct from a negative answer because the two license different actions.
    """
    tokens = [token.strip().lower() for token in stdout.replace("\t", " ").split()]
    if any(token == "true" for token in tokens):
        return True
    if any(token == "false" for token in tokens):
        return False
    return None


def get_tpu_preemptible(name: str, zone: str, project: str) -> bool | None:
    """Ask the API whether a TPU VM runs on spot/preemptible capacity.

    This is the authority for that question. A pod name's `-spot` segment is not: it is
    written only by pods this launcher created, so its absence cannot distinguish
    reserved capacity from a legacy or hand-made name.

    Returns:
        True/False as reported by the API, or None when the answer could not be obtained
        (the pod is gone, the call failed, or the field was absent).
    """
    result = run_gcloud(
        ["compute", "tpus", "tpu-vm", "describe", name, "--zone", zone, f"--format={_PREEMPTIBLE_FORMAT}"],
        project=project,
        check=False,
    )
    if result.returncode != 0:
        logger.warning(
            "Could not read the capacity of TPU %s: %s",
            name,
            (result.stderr or "").strip() or "gcloud failed with no stderr",
        )
        return None
    return parse_preemptible_output(result.stdout)


def create_queued_resource(
    name: str,
    zone: str,
    accelerator_type: str,
    runtime_version: str,
    *,
    project: str,
    spot: bool = False,
    reserved: bool = False,
    scopes: str | None = DEFAULT_SCOPES,
) -> subprocess.CompletedProcess[str]:
    """Create a queued TPU resource.

    Args:
        name: Resource name
        zone: GCP zone
        accelerator_type: TPU accelerator type (e.g., "v6e-8", "v5litepod-128")
        runtime_version: TPU runtime version
        project: GCP project ID
        spot: Whether to use spot/preemptible instances
        reserved: Whether to use reserved capacity
        scopes: Comma-separated access scopes for the VM service account. Defaults to
            DEFAULT_SCOPES; pass None to accept whatever the project default is.

    Returns:
        CompletedProcess result
    """
    args = [
        "compute",
        "tpus",
        "queued-resources",
        "create",
        name,
        "--node-id",
        name,
        "--zone",
        zone,
        "--accelerator-type",
        accelerator_type,
        "--runtime-version",
        runtime_version,
    ]

    if spot:
        args.append("--spot")
    if reserved:
        args.append("--reserved")
    if scopes:
        args.extend(["--scopes", scopes])

    return run_gcloud(args, project=project)


def delete_queued_resource(name: str, zone: str, project: str) -> subprocess.CompletedProcess[str]:
    """Delete a queued TPU resource.

    Args:
        name: Resource name
        zone: GCP zone
        project: GCP project ID

    Returns:
        CompletedProcess result
    """
    return run_gcloud(
        ["compute", "tpus", "queued-resources", "delete", name, "--zone", zone, "--quiet"],
        project=project,
    )


def delete_tpu_vm(name: str, zone: str, project: str) -> subprocess.CompletedProcess[str]:
    """Delete a TPU VM.

    Args:
        name: TPU VM name
        zone: GCP zone
        project: GCP project ID

    Returns:
        CompletedProcess result
    """
    return run_gcloud(
        ["compute", "tpus", "tpu-vm", "delete", name, "--zone", zone, "--quiet"],
        project=project,
    )


# gcloud provisions this key for its own SSH paths; reusing it keeps direct SSH
# authenticating exactly the way `gcloud compute tpus tpu-vm ssh` would.
_GCLOUD_SSH_IDENTITY_FILE = Path.home() / ".ssh" / "google_compute_engine"


def get_worker_external_ips(tpu_name: str, zone: str, project: str) -> list[str] | None:
    """Resolve every worker's external IP from a single describe call.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        project: GCP project ID

    Returns:
        External IPs indexed by worker, or None if the TPU is missing or any
        worker has no external IP.
    """
    node = describe_tpu(tpu_name, zone, project)
    if node is None:
        return None

    ips = [endpoint.get("accessConfig", {}).get("externalIp") for endpoint in node.get("networkEndpoints", [])]
    if not ips or not all(ips):
        return None
    return ips


def direct_worker_ssh_commands(
    tpu_name: str,
    zone: str,
    project: str,
    remote_command: str,
    *,
    num_workers: int,
    ssh_user: str | None = None,
) -> list[str] | None:
    """Build one plain ``ssh`` command line per worker, bypassing gcloud.

    ``gcloud compute tpus tpu-vm ssh`` is a Python entry point that loads the
    Cloud SDK before it ever spawns ssh, and it waits on that ssh rather than
    exec'ing it. A process per worker therefore holds ~20MB resident for the
    whole session, against ~2MB for ssh alone. Resolving the IPs once here lets
    callers that fan out over every worker pay the SDK cost a single time.

    Host keys are deliberately not persisted. gcloud already connects with
    StrictHostKeyChecking=no, and TPU external IPs are recycled across
    allocations, so a known_hosts entry keyed by IP would eventually collide
    with a different host and block the connection.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        project: GCP project ID
        remote_command: Command to run on each worker
        num_workers: Expected worker count, used to reject a stale describe
        ssh_user: Remote Linux user. ``None`` uses gcloud's default user.

    Returns:
        Shell command strings indexed by worker, or None when the direct path
        is unavailable and the caller should fall back to gcloud.
    """
    if not _GCLOUD_SSH_IDENTITY_FILE.exists():
        logger.debug("No gcloud SSH key at %s", _GCLOUD_SSH_IDENTITY_FILE)
        return None

    ips = get_worker_external_ips(tpu_name, zone, project)
    if ips is None:
        logger.debug("Could not resolve worker external IPs for %s", tpu_name)
        return None
    if len(ips) != num_workers:
        logger.debug("Resolved %d worker IPs for %s, expected %d", len(ips), tpu_name, num_workers)
        return None

    user = ssh_user or getpass.getuser()
    return [shlex.join(["ssh", "-t", *direct_ssh_options(), f"{user}@{ip}", remote_command]) for ip in ips]


def direct_ssh_options() -> list[str]:
    """Plain ``ssh`` options that authenticate the way gcloud's TPU SSH path does.

    Host keys are deliberately not persisted; see ``direct_worker_ssh_commands``.

    Raises:
        FileNotFoundError: If gcloud has not provisioned its SSH key on this machine.
    """
    if not _GCLOUD_SSH_IDENTITY_FILE.exists():
        raise FileNotFoundError(
            f"No gcloud SSH key at {_GCLOUD_SSH_IDENTITY_FILE}; run `gcloud compute tpus tpu-vm ssh` once to create it."
        )
    return [
        "-i",
        str(_GCLOUD_SSH_IDENTITY_FILE),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "CheckHostIP=no",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
    ]


def ssh_command(
    tpu_name: str,
    zone: str,
    command: str,
    *,
    project: str,
    worker: str = "all",
    check: bool = True,
    timeout: float | None = None,
    ssh_user: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a command on a TPU via SSH.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        command: Command to execute
        project: GCP project ID
        worker: Worker specification ("all", "0", etc.)
        check: Whether to raise on non-zero exit code
        timeout: Timeout in seconds (None for no timeout)
        ssh_user: Remote Linux user. ``None`` uses gcloud's default user.

    Returns:
        CompletedProcess result

    Raises:
        subprocess.CalledProcessError: If a checked command still fails after all attempts
        subprocess.TimeoutExpired: If timeout is reached

    Note:
        Any nonzero checked command sent to all workers is retried on every
        worker. Such commands must be safe to repeat.
    """
    target = f"{ssh_user}@{tpu_name}" if ssh_user else tpu_name
    gcloud_args = [
        "compute",
        "tpus",
        "tpu-vm",
        "ssh",
        target,
        "--zone",
        zone,
        f"--worker={worker}",
        f"--command={command}",
    ]
    # `worker="all"` batches SSH to every host and returns a nonzero aggregate
    # status if any host fails. Retrying reruns the command on every host, so
    # checked all-worker callers must make their commands idempotent.
    max_attempts = 10 if worker == "all" and check else 1
    for attempt in range(1, max_attempts + 1):
        try:
            return run_gcloud(gcloud_args, project=project, check=check, timeout=timeout)
        except subprocess.CalledProcessError:
            if attempt == max_attempts:
                raise
            logger.warning(
                "worker=all SSH to %s failed (attempt %d/%d); retrying in 10s...", tpu_name, attempt, max_attempts
            )
            time.sleep(10)
    raise AssertionError("unreachable: ssh_command retry loop always returns or raises")
