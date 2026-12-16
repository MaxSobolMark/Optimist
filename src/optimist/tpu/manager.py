"""High-level TPU management functions."""

import dataclasses
import logging
import subprocess
import time

from optimist.tpu.config import TPUConfigWithType
from optimist.tpu.config import check_destruction_allowed
from optimist.tpu.config import get_tpu_config
from optimist.tpu.config import get_tpu_name_prefix
from optimist.tpu.config import parse_pod_name
from optimist.tpu.config import resolve_is_spot
from optimist.tpu.gcloud import TPU_STATE_NOT_FOUND
from optimist.tpu.gcloud import TPU_STATE_UNKNOWN
from optimist.tpu.gcloud import create_queued_resource
from optimist.tpu.gcloud import delete_queued_resource
from optimist.tpu.gcloud import delete_tpu_vm
from optimist.tpu.gcloud import describe_queued_resource
from optimist.tpu.gcloud import describe_tpu
from optimist.tpu.gcloud import get_tpu_preemptible
from optimist.tpu.gcloud import get_tpu_state
from optimist.tpu.gcloud import list_queued_resources
from optimist.tpu.gcloud import list_tpus
from optimist.tpu.gcloud import ssh_command

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class TPUAllocation:
    """A TPU name paired with its exact zone-specific deployment."""

    name: str
    config: TPUConfigWithType
    created: bool = False
    """Whether this call itself created the pod, as opposed to reusing one that already
    existed. A brand-new pod reports READY before SSH actually accepts connections, so a
    caller adopting a possibly-running job must skip that probe on it -- a pod this call
    just created cannot yet have a job running on it to adopt."""


def _resource_short_name(full_name: str) -> str:
    """Return the final component of a gcloud resource path."""
    return full_name.rsplit("/", 1)[-1]


def _matches_indexed_pod(name: str, prefix: str) -> bool:
    """Require exactly one numeric index after the owner, capacity and shape."""
    stem, _, index = name.rpartition("-")
    return stem == prefix and index.isascii() and index.isdecimal()


def find_available_tpu(
    tpu_type: str,
    *,
    user: str,
    spot: bool | None = None,
    profile: str | None = None,
) -> str | None:
    """Find an existing TPU that is ready and has no python processes running.

    Only pods matching this launch's own name prefix are considered, so the search is
    scoped to the same owner AND the same capacity (spot vs reserved) — a spot launch
    never reuses a reserved pod or another collaborator's pod, and vice versa. The
    prefix therefore depends on the effective spot choice, so ``spot`` must match
    what `create_tpu` was (or will be) called with.

    Args:
        tpu_type: TPU type string like "v6e-8"
        user: Registered TPU user whose resource namespace to search.
        spot: Tri-state override for the registry's spot/reserved default,
            resolved into the name prefix's capacity marker. None keeps
            TPUConfig.is_spot; True forces spot; False forces reserved.
        profile: Optional deployment-profile name selecting which zone/project to
            search; None uses the family default.

    Returns:
        Name of an available TPU, or None if none found
    """
    config = get_tpu_config(tpu_type, user=user, profile=profile)
    effective_is_spot = resolve_is_spot(config_is_spot=config.is_spot, spot_override=spot)
    tpu_name_prefix = get_tpu_name_prefix(
        tpu_type,
        resource_owner=config.resource_owner,
        is_spot=effective_is_spot,
    )

    tpus = list_tpus(config.zone, config.project)

    for tpu in tpus:
        full_name = tpu.get("name", "")
        name = _resource_short_name(full_name)
        state = tpu.get("state", "")
        accelerator_type = tpu.get("acceleratorType", "")

        if not _matches_indexed_pod(name, tpu_name_prefix):
            continue

        if state != "READY":
            logger.debug("TPU %s is not READY (state=%s)", name, state)
            continue

        if _resource_short_name(accelerator_type) not in (config.accelerator_type, config.tpu_type):
            logger.debug("TPU %s has wrong accelerator type: %s", name, accelerator_type)
            continue

        if is_tpu_available(name, config.zone, config.project, ssh_user=config.ssh_user):
            logger.info("Found available TPU: %s", name)
            return name

    return None


def is_tpu_available(
    tpu_name: str,
    zone: str,
    project: str,
    *,
    ssh_user: str | None,
) -> bool:
    """Check if a TPU has no python processes running.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        project: GCP project ID
        ssh_user: Remote Linux user, or ``None`` to use gcloud's identity.

    Returns:
        True if no python processes are running
    """
    try:
        result = ssh_command(
            tpu_name,
            zone,
            "pgrep python || true",
            project=project,
            worker="0",
            check=False,
            ssh_user=ssh_user,
        )
        has_python = bool(result.stdout.strip())
        if has_python:
            logger.debug("TPU %s has python processes running", tpu_name)
        return not has_python
    except Exception as error:
        logger.warning("Failed to check TPU %s availability: %s", tpu_name, error)
        return False


# Upper bound on how many "already exists" rejections one create_tpu call absorbs before
# giving up. The budget is spent by TWO different sources, not just contention: a
# concurrent sibling launch burns one slot per collision (bounded by realistic fleet
# concurrency), but a leaked SUSPENDED queued resource burns one slot on EVERY future
# call, permanently -- e.g. a spot pod preempted while its launcher was killed, so
# nothing ever ran the delete that would have freed the name. The listing filter (`NOT
# state.state=SUSPENDED`) cannot see that resource at all, so the scan below keeps
# re-offering its index forever. The bound is set far above any realistic amount of
# concurrency so legitimate contention never trips it; hitting it means leaked names
# have accumulated and need reclaiming (see the log line below), not that concurrency
# briefly spiked.
_CREATE_TPU_MAX_NAME_CONFLICTS = 32


def _is_queued_resource_name_conflict(error: subprocess.CalledProcessError) -> bool:
    """Whether a queued-resource create was rejected because the name is already taken.

    gcloud reports the collision on stderr as "... already exists" (some API versions
    surface the bare ALREADY_EXISTS status instead) with exit code 1.

    This cannot distinguish a genuine sibling's claim from this launch's OWN create
    having actually committed server-side while the response was lost -- a transport
    blip surfaces the retry as ALREADY_EXISTS for a create that already succeeded. In
    that case the loop below still advances to the next index, and the orphaned queued
    resource is left to provision a pod that bills unnoticed; under --fresh-pod nothing
    will ever adopt it, since the idle-pod search is skipped entirely for that launch
    kind. There is no createTime heuristic reliable enough to tell the two cases apart
    from here, so this is left undecided in code -- the conflict log line in create_tpu
    names the colliding resource and how to reclaim it, so a human can inspect it and
    judge which case it was.
    """
    stderr = (error.stderr or "").lower()
    return "already exists" in stderr or "already_exists" in stderr


def create_tpu(
    tpu_type: str,
    *,
    user: str,
    spot: bool | None = None,
    profile: str | None = None,
) -> str:
    """Create a queued TPU resource under the next free managed name.

    Args:
        tpu_type: TPU type string like "v6e-8"
        user: Registered TPU user whose resource namespace owns the new TPU.
        spot: Capacity mode override. None uses the per-family default
            and True or False forces spot or reserved capacity.
        profile: Optional deployment-profile name selecting which zone/project/bucket
            to provision in; None uses the family default.

    Returns:
        Name of the created TPU
    """
    config = get_tpu_config(tpu_type, user=user, profile=profile)
    effective_is_spot = resolve_is_spot(config_is_spot=config.is_spot, spot_override=spot)
    tpu_name_prefix = get_tpu_name_prefix(
        tpu_type,
        resource_owner=config.resource_owner,
        is_spot=effective_is_spot,
    )

    # `cleanup_preempted` is intentionally NOT called here: it would delete
    # preempted TPUs project-wide, including ones a concurrent run_on_tpu.py
    # is mid-recovery on. Preempted indices appear in `list_tpus` and so are
    # skipped via `existing_names`; they accumulate until manually cleaned.

    existing_names: set[str] = set()

    queued = list_queued_resources(
        config.zone,
        config.project,
        filter_expr=f"NOT state.state=SUSPENDED AND name~'^{tpu_name_prefix}-'",
    )
    for queued_resource in queued:
        existing_names.add(_resource_short_name(queued_resource.get("name", "")))

    tpus = list_tpus(config.zone, config.project)
    for tpu in tpus:
        name = _resource_short_name(tpu.get("name", ""))
        if name.startswith(f"{tpu_name_prefix}-"):
            existing_names.add(name)

    # The scan below is only advisory. Between the listing and the create, a concurrent
    # launch can claim the same index, and a queued resource whose deletion has passed
    # SUSPENDED is filtered out of the listing while its name is still held. The
    # queued-resource API enforces name uniqueness atomically, so it -- not the scan --
    # is the real reservation: an "already exists" rejection marks the name taken and
    # the next index is tried, while any other failure propagates.
    next_index = 0
    conflicted_names: list[str] = []
    for _ in range(_CREATE_TPU_MAX_NAME_CONFLICTS):
        while f"{tpu_name_prefix}-{next_index}" in existing_names:
            next_index += 1
        tpu_name = f"{tpu_name_prefix}-{next_index}"

        logger.info("Creating TPU %s with type %s", tpu_name, config.accelerator_type)
        try:
            create_queued_resource(
                name=tpu_name,
                zone=config.zone,
                accelerator_type=config.accelerator_type,
                runtime_version=config.runtime_version,
                project=config.project,
                spot=effective_is_spot,
                reserved=not effective_is_spot,
            )
        except subprocess.CalledProcessError as error:
            if not _is_queued_resource_name_conflict(error):
                raise
            logger.info(
                "TPU name %s is already taken; trying the next index. If this name is a leaked queued "
                "resource (e.g. SUSPENDED with no VM, orphaned by a launcher that died before cleanup), "
                "reclaim it with: gcloud compute tpus queued-resources delete %s --zone=%s --project=%s --quiet",
                tpu_name,
                tpu_name,
                config.zone,
                config.project,
            )
            existing_names.add(tpu_name)
            conflicted_names.append(tpu_name)
            continue
        return tpu_name

    raise RuntimeError(
        f"Gave up creating a TPU under prefix '{tpu_name_prefix}-' after {_CREATE_TPU_MAX_NAME_CONFLICTS} name "
        f"conflicts ({', '.join(conflicted_names)}). Concurrent launches cannot explain this many collisions; "
        "the likely cause is leaked SUSPENDED queued resources that the listing filter cannot see but that "
        "still hold their names (e.g. a preempted spot pod whose launcher died before cleanup ran). Reclaim "
        f"each with: gcloud compute tpus queued-resources delete NAME --zone={config.zone} "
        f"--project={config.project} --quiet"
    )


def named_tpu_exists(tpu_name: str, zone: str, project: str) -> bool:
    """Whether a TPU with this exact name exists as a VM or a queued resource.

    A queued resource that is still provisioning has no VM yet, so both surfaces
    must be checked before concluding the name is free.

    Raises:
        RuntimeError: when the VM state could not be read. Treating an unreadable
            answer as "does not exist" could let `create_named_tpu` attempt to
            create a name that is actually already taken.
    """
    state = get_tpu_state(tpu_name, zone, project)
    if state == TPU_STATE_UNKNOWN:
        raise RuntimeError(
            f"Could not determine whether TPU {tpu_name} exists in {zone}; check credentials and connectivity."
        )
    if state != TPU_STATE_NOT_FOUND:
        return True
    return describe_queued_resource(tpu_name, zone, project) is not None


def create_named_tpu(
    tpu_name: str,
    tpu_type: str,
    *,
    user: str,
    spot: bool | None = None,
    profile: str | None = None,
) -> None:
    """Create a queued resource under an explicit name (no auto-indexing).

    Unlike `create_tpu`, the caller fixes the name. Used by the pinned-name path
    so `--tpu-name` creates that exact TPU on demand when it doesn't exist yet.

    Args:
        tpu_name: Exact name to create.
        tpu_type: TPU type string like "v5e-128".
        user: Registered TPU user selecting storage and deployment identity.
        spot: Capacity mode override. None uses the per-family default (v6e spot,
            v5e reserved); True forces spot/preemptible; False forces reserved.
        profile: Optional deployment profile.
    """
    config = get_tpu_config(tpu_type, user=user, profile=profile)
    logger.info("Creating named TPU %s with type %s", tpu_name, config.accelerator_type)

    effective_is_spot = resolve_is_spot(config_is_spot=config.is_spot, spot_override=spot)
    create_queued_resource(
        name=tpu_name,
        zone=config.zone,
        accelerator_type=config.accelerator_type,
        runtime_version=config.runtime_version,
        project=config.project,
        spot=effective_is_spot,
        reserved=not effective_is_spot,
    )


def wait_for_tpu_ready(
    tpu_name: str,
    zone: str,
    project: str,
    timeout: float = 600,
    poll_interval: float = 10,
) -> bool:
    """Wait for a TPU to become READY.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        project: GCP project ID
        timeout: Maximum time to wait in seconds
        poll_interval: Time between status checks in seconds

    Returns:
        True if TPU is READY, False if timeout reached
    """
    start_time = time.time()
    last_state = None

    while time.time() - start_time < timeout:
        state = get_tpu_state(tpu_name, zone, project)

        if state != last_state:
            logger.info("TPU %s state: %s", tpu_name, state)
            last_state = state

        if state == "READY":
            return True

        if state == "PREEMPTED":
            logger.warning("TPU %s was preempted", tpu_name)
            return False

        # Before the VM exists a describe legitimately reports NOT_FOUND, so during
        # provisioning the queued resource -- not the VM -- is what carries progress.
        # UNKNOWN takes the same branch because it used to arrive as the same `None`,
        # and probing the queue is harmless when the API cannot be reached anyway.
        if state in (TPU_STATE_NOT_FOUND, TPU_STATE_UNKNOWN):
            queued = describe_queued_resource(tpu_name, zone, project)
            if queued:
                qr_state = queued.get("state", {}).get("state", "UNKNOWN")
                if qr_state != last_state:
                    logger.info("Queued resource %s state: %s", tpu_name, qr_state)
                    last_state = qr_state
                if qr_state == "SUSPENDED":
                    logger.warning("Queued resource %s was suspended", tpu_name)
                    return False
                if qr_state == "FAILED":
                    # A rejected spot request lands FAILED and stays there -- the name
                    # is held until the resource is force-deleted -- so waiting longer
                    # can never produce a pod.
                    logger.warning("Queued resource %s failed; the capacity request was rejected", tpu_name)
                    return False

        time.sleep(poll_interval)

    logger.warning("Timeout waiting for TPU %s to become READY", tpu_name)
    return False


def _delete_preempted_tpu_vms(
    config: TPUConfigWithType,
    tpu_name_prefix: str,
    only_name: str | None,
) -> None:
    """Delete preempted VMs inside one owner, capacity, and shape namespace."""
    tpus = list_tpus(config.zone, config.project)
    for tpu in tpus:
        full_name = tpu.get("name", "")
        name = _resource_short_name(full_name)
        state = tpu.get("state", "")
        accelerator_type = tpu.get("acceleratorType", "")

        if not _matches_indexed_pod(name, tpu_name_prefix):
            continue
        if _resource_short_name(accelerator_type) not in (config.accelerator_type, config.tpu_type):
            continue
        if state != "PREEMPTED":
            continue
        if only_name is not None and name != only_name:
            continue

        logger.info("Deleting preempted TPU VM: %s", name)
        try:
            delete_tpu_vm(name, config.zone, config.project)
        except Exception as error:
            logger.warning("Failed to delete preempted TPU %s: %s", name, error)


def _delete_stale_queued_resources(
    config: TPUConfigWithType,
    tpu_name_prefix: str,
    only_name: str | None,
) -> None:
    """Delete suspended queues and active queues whose VM no longer exists."""
    queued_resources = list_queued_resources(
        config.zone,
        config.project,
        filter_expr=(
            f"tpu.nodeSpec.node.acceleratorType={config.tpu_type} OR "
            f"tpu.nodeSpec.node.acceleratorType={config.accelerator_type}"
        ),
    )
    active_vm_names = {_resource_short_name(tpu.get("name", "")) for tpu in list_tpus(config.zone, config.project)}
    for queued_resource in queued_resources:
        full_name = queued_resource.get("name", "")
        name = _resource_short_name(full_name)
        if not _matches_indexed_pod(name, tpu_name_prefix):
            continue
        if only_name is not None and name != only_name:
            continue
        queued_resource_state = queued_resource.get("state", {}).get("state", "")
        if queued_resource_state == "SUSPENDED":
            reason = "suspended"
        elif queued_resource_state == "ACTIVE" and name not in active_vm_names:
            reason = "active-but-vm-missing"
        else:
            continue
        logger.info("Deleting queued resource %s (%s)", name, reason)
        try:
            delete_queued_resource(name, config.zone, config.project)
        except Exception as error:
            logger.warning("Failed to delete queued resource %s: %s", name, error)


def cleanup_vanished_queue(tpu_name: str, config: TPUConfigWithType, *, spot: bool | None) -> None:
    """A VM can disappear before the service finishes suspending its spot queue.

    A missing VM alone is no reason to delete a queue. Never sweep the fleet or delete a VM here.
    """
    pod = parse_pod_name(tpu_name)
    if (
        pod is None
        or not pod.is_spot
        or pod.owner != config.resource_owner
        or f"{pod.family}-{pod.size}" != config.tpu_type
        or not resolve_is_spot(config_is_spot=config.is_spot, spot_override=spot)
    ):
        return

    # A delete during SUSPENDING can be rejected. Wait only for an observed service transition.
    deadline = time.monotonic() + 300
    while True:
        queue = describe_queued_resource(tpu_name, config.zone, config.project)
        if not queue or _resource_short_name(queue.get("name", "")) != tpu_name:
            return
        state = queue.get("state", {})
        if state.get("stateInitiator") != "SERVICE":
            return
        if state.get("state") == "SUSPENDED":
            break
        if state.get("state") != "SUSPENDING":
            return
        if time.monotonic() >= deadline:
            logger.warning("Queued resource %s is still suspending after five minutes. Check it manually.", tpu_name)
            return
        time.sleep(10)

    if get_tpu_state(tpu_name, config.zone, config.project) != TPU_STATE_NOT_FOUND:
        logger.warning("Cannot confirm %s is still absent. Leaving its queue untouched.", tpu_name)
        return
    logger.info("Deleting service-suspended queue for missing TPU %s", tpu_name)
    try:
        delete_queued_resource(tpu_name, config.zone, config.project)
    except subprocess.CalledProcessError as error:
        logger.warning("Failed to delete queued resource %s: %s", tpu_name, error)


def cleanup_preempted(
    tpu_type: str,
    *,
    user: str,
    only_name: str | None = None,
    spot: bool | None = None,
    profile: str | None = None,
) -> None:
    """Delete stale resources inside one owner, capacity, and shape namespace.

    ``only_name`` narrows the cleanup further, but it must still match the
    profile-derived managed-name prefix.
    """
    config = get_tpu_config(tpu_type, user=user, profile=profile)
    effective_is_spot = resolve_is_spot(config_is_spot=config.is_spot, spot_override=spot)
    tpu_name_prefix = get_tpu_name_prefix(
        tpu_type,
        resource_owner=config.resource_owner,
        is_spot=effective_is_spot,
    )
    _delete_preempted_tpu_vms(config, tpu_name_prefix, only_name)
    _delete_stale_queued_resources(config, tpu_name_prefix, only_name)


# How often `recreate_tpu` re-issues the queued-resource delete while waiting for the name to free.
_QUEUE_REDELETE_INTERVAL_SECONDS = 60.0


def wait_for_queue_name_free(
    name: str,
    zone: str,
    project: str,
    timeout: float = 600,
    poll_interval: float = 10,
    redelete_interval: float | None = None,
) -> bool:
    """Block until a queued-resource name is fully released for re-creation.

    After `delete_queued_resource(name)`, gcloud transitions the resource
    through SUSPENDING for typically 1-5 minutes before the name is
    actually free. During that window, `create_queued_resource(name)`
    fails with exit 1 ("resource already exists"). This polls
    `describe_queued_resource` until it returns None (resource fully
    deleted) or the deadline passes.

    With `redelete_interval` set, the delete is re-issued every that many seconds. A delete
    that lands while the resource is still SUSPENDING is rejected and the resource settles into
    SUSPENDED with no delete in flight, so polling alone would run out the caller's whole
    timeout while the reservation keeps holding chips against project quota.

    Returns True when the name is free, False on timeout.
    """
    start = time.time()
    last_state = None
    next_redelete = None if redelete_interval is None else start + redelete_interval
    while time.time() - start < timeout:
        queued_resource = describe_queued_resource(name, zone, project)
        if queued_resource is None:
            return True
        state = queued_resource.get("state", {}).get("state", "UNKNOWN")
        if state != last_state:
            logger.info("Waiting for queue %s to free; state=%s", name, state)
            last_state = state
        now = time.time()
        if next_redelete is not None and now >= next_redelete:
            next_redelete = now + redelete_interval
            try:
                delete_queued_resource(name, zone, project)
                logger.info("Re-issued delete for queue %s (state=%s)", name, state)
            except Exception as error:
                # Expected while the resource is still SUSPENDING; the next interval tries again.
                logger.info("Re-issued delete for queue %s failed (state=%s): %s", name, state, error)
        time.sleep(poll_interval)
    logger.warning("Timeout waiting for queue name %s to free", name)
    return False


def is_tpu_preempted(tpu_name: str, zone: str, project: str) -> bool:
    """Check if a TPU has been preempted, service-suspended, or taken down for maintenance.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        project: GCP project ID

    Returns:
        True if the VM is PREEMPTED or in maintenance, or if its queued
        resource is being suspended by the service while the VM is deleting
        or gone. False otherwise -- including when the state could not be
        read: preemption is a verdict that licenses recreation, so an
        unreadable state must not be read as one.
    """
    state = get_tpu_state(tpu_name, zone, project)
    if state == "PREEMPTED":
        return True
    if state == "READY":
        tpu = describe_tpu(tpu_name, zone, project)
        if tpu is not None and tpu.get("health") == "UNHEALTHY_MAINTENANCE":
            return True
    if state not in (TPU_STATE_NOT_FOUND, "DELETING"):
        return False

    queued_resource = describe_queued_resource(tpu_name, zone, project)
    if queued_resource is None:
        return False
    queued_state = queued_resource.get("state", {})
    return queued_state.get("state") in ("SUSPENDING", "SUSPENDED") and queued_state.get("stateInitiator") == "SERVICE"


def check_pod_may_be_recreated(tpu_name: str, config: TPUConfigWithType, *, allow_foreign_pod: bool = False) -> None:
    """Probe a pod and apply `check_destruction_allowed` to what comes back.

    The capacity probe is skipped when the pod is already gone or unreadable, because
    there is then nothing to describe -- the gate decides those cases from the state
    alone.

    Raises:
        PodDestructionRefusedError: when the pod cannot be shown safe to destroy.
    """
    tpu_state = get_tpu_state(tpu_name, config.zone, config.project)
    api_is_spot = (
        None
        if tpu_state in (TPU_STATE_NOT_FOUND, TPU_STATE_UNKNOWN)
        else get_tpu_preemptible(tpu_name, config.zone, config.project)
    )
    check_destruction_allowed(
        tpu_name,
        config,
        tpu_state=tpu_state,
        api_is_spot=api_is_spot,
        allow_foreign_pod=allow_foreign_pod,
    )


def recreate_tpu(
    tpu_name: str,
    tpu_type: str,
    timeout: float = 600,
    *,
    user: str,
    spot: bool | None = None,
    profile: str | None = None,
    allow_foreign_pod: bool = False,
) -> bool:
    """Delete and recreate a TPU pod.

    This deletes both the TPU VM and any associated queued resource,
    then creates a new one with the same name.

    Refuses outright for pods that cannot be shown to be ours, disposable spot capacity
    (see `check_destruction_allowed`). That refusal raises rather than returning False:
    False means "recovery was attempted and failed", whereas this is the launcher
    declining to destroy something in the first place, and the two must not be
    indistinguishable to a caller deciding whether to retry.

    Args:
        tpu_name: TPU VM name to recreate
        tpu_type: TPU type string like "v6e-8"
        timeout: Timeout in seconds for waiting for TPU to become ready
        user: Registered TPU user selecting storage and deployment identity.
        spot: Capacity mode override forwarded to the recreated resource. None
            keeps the deployment default. Preemption recovery must pass the same
            override used at creation.
        profile: Optional deployment-profile name selecting which zone/project to
            recreate in; None uses the family default. Kept stable across a recreate.
        allow_foreign_pod: Permit acting on a pod whose name says it belongs to another
            owner. Set only when that owner has actually cleared its use.

    Returns:
        True if recreation was successful, False otherwise

    Raises:
        PodDestructionRefusedError: when the pod may not be destroyed.
    """
    config = get_tpu_config(tpu_type, user=user, profile=profile)
    check_pod_may_be_recreated(tpu_name, config, allow_foreign_pod=allow_foreign_pod)

    logger.info("Deleting TPU VM %s...", tpu_name)
    try:
        delete_tpu_vm(tpu_name, config.zone, config.project)
        logger.info("Deleted TPU VM %s", tpu_name)
    except Exception as error:
        logger.warning("Failed to delete TPU VM %s (may not exist): %s", tpu_name, error)

    logger.info("Deleting queued resource %s (if exists)...", tpu_name)
    try:
        delete_queued_resource(tpu_name, config.zone, config.project)
        logger.info("Deleted queued resource %s", tpu_name)
    except Exception as error:
        # Not fatal: a delete during the SUSPENDING transition is rejected; the wait below keeps
        # re-issuing it.
        logger.warning(
            "Failed to delete queued resource %s (may not exist); wait_for_queue_name_free retries: %s",
            tpu_name,
            error,
        )

    # `create_queued_resource(name)` fails with "already exists" until the old name is released.
    if not wait_for_queue_name_free(
        tpu_name, config.zone, config.project, timeout=timeout, redelete_interval=_QUEUE_REDELETE_INTERVAL_SECONDS
    ):
        logger.error("Queue name %s never freed; cannot recreate", tpu_name)
        return False

    logger.info("Creating new TPU %s with type %s...", tpu_name, config.accelerator_type)
    try:
        effective_is_spot = resolve_is_spot(config_is_spot=config.is_spot, spot_override=spot)
        create_queued_resource(
            name=tpu_name,
            zone=config.zone,
            accelerator_type=config.accelerator_type,
            runtime_version=config.runtime_version,
            project=config.project,
            spot=effective_is_spot,
            reserved=not effective_is_spot,
        )
    except Exception as error:
        logger.error("Failed to create TPU %s: %s", tpu_name, error)
        return False

    # Wait for TPU to become ready
    logger.info("Waiting for TPU %s to become ready...", tpu_name)
    if not wait_for_tpu_ready(tpu_name, config.zone, config.project, timeout=timeout):
        logger.error("TPU %s did not become ready within %ss", tpu_name, timeout)
        return False

    logger.info("TPU %s recreated successfully", tpu_name)
    return True
