#!/usr/bin/env python3
"""Run and monitor a command on a managed TPU.

The launcher provisions or reuses a TPU, verifies its configured storage and host
tooling, synchronizes the local checkout, and monitors the remote tmux job. It
can recover a checkpoint-resumable command after spot preemption and adopt a job
already running on a pod. For a user with a supervisor pod, the launcher itself is started on that pod and
this command returns once it is running there.

This example uses the sample profile on a machine that stays online. It can provision a billable
TPU. Choose a new checkout path under your configured user directory for each launch.

    python -m scripts.run_on_tpu \
      --user ada --tpu-type v6e-8 --supervise-from-here \
      --working-dir /nfs/shared/ada/optimist-runs/probe-001 \
      --command ".venv/bin/python -c 'import jax; print(jax.local_device_count())'"
"""

from collections.abc import Mapping
import dataclasses
import datetime
import logging
import os
from pathlib import Path
from pathlib import PurePosixPath
import posixpath
import secrets
import shlex
import subprocess
import sys
import time
from typing import Literal

import tyro

from optimist.tpu.adopt import decide_adoption
from optimist.tpu.code_sync import install_deps
from optimist.tpu.code_sync import sync_code
from optimist.tpu.config import TPU_USERS
from optimist.tpu.config import PodDestructionRefusedError
from optimist.tpu.config import TPUConfigWithType
from optimist.tpu.config import check_bucket_region_matches_zone
from optimist.tpu.config import get_tpu_config
from optimist.tpu.config import get_worker_count
from optimist.tpu.config import infer_tpu_type_from_name
from optimist.tpu.config import parse_pod_name
from optimist.tpu.gcloud import ssh_command
from optimist.tpu.job import JobRunner
from optimist.tpu.manager import TPUAllocation
from optimist.tpu.manager import check_pod_may_be_recreated
from optimist.tpu.manager import cleanup_preempted
from optimist.tpu.manager import cleanup_vanished_queue
from optimist.tpu.manager import create_named_tpu
from optimist.tpu.manager import create_tpu
from optimist.tpu.manager import find_available_tpu
from optimist.tpu.manager import is_tpu_preempted
from optimist.tpu.manager import named_tpu_exists
from optimist.tpu.manager import recreate_tpu
from optimist.tpu.manager import wait_for_tpu_ready
from optimist.tpu.setup import SetupVerificationResult
from optimist.tpu.setup import keep_shared_memory_across_logouts
from optimist.tpu.setup import setup_tpu
from optimist.tpu.setup import verify_setup
from optimist.tpu.slack import SlackNotifier
from optimist.tpu.slack import _format_duration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

_TPU_LIBTPU_DEFAULT_FLAGS = (
    "--xla_enable_async_all_gather=true",
    "--xla_tpu_enable_async_collective_fusion=true",
    "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true",
    "--xla_tpu_overlap_compute_collective_tc=true",
    # Each rerun reschedules the collective overlap under a smaller memory budget, and only happens
    # when the previous schedule did not fit. A measured five-way video step sat within ~1% of v5e
    # HBM, where two reruns still left it 0.1-0.2 GB over and four fit at an unchanged step time.
    "--xla_latency_hiding_scheduler_rerun=4",
)
_TPU_LIBTPU_FLAG_VALUES_BY_FAMILY: Mapping[str, Mapping[str, str]] = {
    # libtpu warns that AllGather continuation fusion is unsupported on platforms other than v5e and
    # might cause incorrect results or hangs. On v4, leaving it on also made XLA buffer assignment take
    # 71.7 min instead of ~2.5 min for the LTX MoT experts at gradient accumulation 2 on a v4-64.
    "v4": {"--xla_tpu_enable_async_collective_fusion_fuse_all_gather": "false"},
}


@dataclasses.dataclass(frozen=True)
class TPUJobConfig:
    """Configuration for a TPU job launch."""

    tpu_type: str
    """TPU family and shape, such as ``v6e-8`` or ``v5e-128``."""

    command: str
    """Shell command to run on every TPU worker."""

    user: str
    """Registered TPU user selecting resource, storage, and SSH identity."""

    working_dir: str | None = None
    """Absolute checkout path below the user's NFS directory or remote home. Defaults to
    batch_value_learning under that root. Choose a fresh path to isolate code and dependencies."""

    shared_cache_root: str | None = None
    """Cache directory. Defaults to the deployment's user-scoped cache."""

    tpu_name: str | None = None
    """TPU name to reuse or create."""

    fresh_pod: bool = False
    """Always provision a brand-new pod instead of reusing an idle one. The idle-pod
    search cannot tell a free pod from a sibling launch's pod that is still in its setup
    phase (code sync and venv install run for minutes before any python process exists),
    so concurrent launches on one profile can land on the same pod. With this set, each
    launch creates its own pod and the queued-resource API arbitrates name collisions.
    Incompatible with --tpu-name, which pins a specific existing pod, and with
    --restart-existing, which has nothing running yet on a brand-new pod to restart."""

    spot: bool | None = None
    """Override the registry's spot/reserved default for this launch. None uses the
    deployment's default; True forces spot/preemptible; False forces reserved."""

    tpu_profile: str | None = None
    """Deployment profile selecting placement."""

    sync_code: bool = True
    """Synchronize the local checkout and dependencies before launch. Sync can overwrite files
    in an active checkout and leaves stale files in place. A supervisor can sync before checking
    the target pod. Keep the source checkout unchanged across retries.
    With --no-sync-code a per-host working dir is left untouched. On shared NFS
    the launcher still probes the venv, repairs a missing pod-local interpreter
    and refuses an absent venv (see `decide_venv_action`)."""

    install_deps: bool = False
    """Force a `uv sync` of the venv on the TPU before launching, even when
    `<working_dir>/.venv` already exists. Without this flag, shared venvs are installed
    if absent (only with code sync), retained if usable, or repaired if their interpreter
    is missing. A broken interpreter is refused even with this flag. Shared-NFS working
    dirs install on worker 0 only; per-host working dirs install on all workers on every
    code-syncing launch regardless of this flag (the install is idempotent). Dependencies
    are installed only alongside a code sync, so combining it with --no-sync-code is
    rejected."""

    local_code_dir: str = dataclasses.field(default_factory=lambda: str(Path(__file__).resolve().parents[1]))
    """Local checkout to synchronize. Defaults to the checkout containing this script."""

    retry_on_preemption: bool = False
    """Reallocate TPU capacity after preemption and rerun the command."""

    poll_interval: int = 30
    """Seconds between remote job-status checks."""

    wait_timeout: int = 86400
    """Seconds to wait for TPU provisioning or recreation."""

    setup_verification_timeout: int = 120
    """Seconds to wait for all-worker setup verification."""

    force_shared_venv_install: bool = False
    """Run `uv sync` on a shared-filesystem venv even while another pod has a live job
    using it. Off by default: modifying the shared environment can disrupt that job.
    Set this only when every pod listed in the refusal is known to be done with it."""

    allow_foreign_pod: bool = False
    """Permit deleting and recreating a pod whose name says it belongs to another owner.
    Off by default: a preempted borrowed pod alarms and stops rather than being recreated
    under our own config, because recreating a collaborator's pod claims capacity in
    their namespace and destroys whatever they had on it. Set this only when that owner
    has actually cleared it."""

    adopt: bool = False
    """Attach to a job already running on the pod instead of starting one, and monitor it
    from this launcher. The job must match this launch's working dir and command. Use it to regain
    supervision after the launcher died but the run did not -- a detached tmux job
    survives a closed laptop or an expired credential, but nothing is then watching for a
    preemption. Skips setup and code sync, which the running job already has. Refuses
    rather than starting when there is no matching job, so a mistyped pod name cannot
    silently become an unwanted fresh run."""

    restart_existing: bool = False
    """Stop a matching launcher session and start a new job. The working directory must match.
    Use --no-sync-code for a prepared shared checkout to avoid rewriting it during supervisor
    handoff. Inspect remaining training processes before retrying a failed stop."""

    inspect_only: bool = False
    """Report what is running on the pod and exit without changing anything. Requires
    --tpu-name, since inspecting is a question about a specific pod and must never
    provision one to answer it."""

    supervise_from_here: bool = False
    """Run the launcher on this machine even though the user has a supervisor pod. By
    default such a user's launch is handed to that pod, because the launcher must stay
    up for as long as the job runs. Set this on a machine that stays up, for a working
    dir the supervisor pod cannot reach. The launcher started on the supervisor pod runs with this set.
    Handoff uses the supervisor service's LIBTPU_INIT_ARGS and Slack settings. Local environment
    variables are not forwarded."""


def _validate_retry_command(command: str, *, retry_on_preemption: bool) -> None:
    """Reject commands with flags known to make a preemption retry unsafe."""
    if not retry_on_preemption:
        return

    command_tokens = shlex.split(command)
    if "--overwrite" in command_tokens:
        raise ValueError(
            "--retry-on-preemption cannot be combined with --overwrite because a retry would delete prior progress"
        )
    if "--resume" not in command_tokens:
        raise ValueError("--retry-on-preemption requires the remote command to include --resume")


def _validate_retry_pod_name(tpu_name: str | None, *, retry_on_preemption: bool) -> None:
    """Reject a pinned pod name that the preemption retry would later refuse to recreate.

    `check_destruction_allowed` refuses to recreate a pod whose name does not parse or
    lacks the spot marker, so such a launch would run until its first preemption and then
    stop. Only the name is checked here; the gate's reserved-pod, ownership, and API
    preemptibility checks still apply at preemption time.
    """
    if not retry_on_preemption or tpu_name is None:
        return
    parsed = parse_pod_name(tpu_name)
    if parsed is None or not parsed.is_spot:
        raise ValueError(
            f"--retry-on-preemption cannot recreate '{tpu_name}': a pod is recreated only when its name follows "
            "'<family>-<owner>-spot-<size>[-<index>]'. Name the pod accordingly, "
            "e.g. 'v5e-example-spot-64-1'."
        )


def _remote_subdirectory(path: str, *, field_name: str, remote_root: str) -> str:
    """Normalize an absolute path and require it to be below the selected remote root."""
    normalized_path = posixpath.normpath(path)
    normalized_root = posixpath.normpath(remote_root)
    if not posixpath.isabs(normalized_path):
        raise ValueError(f"{field_name} must be an absolute path below the remote root {normalized_root!r}")

    candidate = PurePosixPath(normalized_path)
    root = PurePosixPath(normalized_root)
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(f"{field_name} must be a subdirectory of the remote root {normalized_root!r}")
    return normalized_path


def _resolve_remote_paths(config: TPUJobConfig, tpu_config: TPUConfigWithType) -> TPUJobConfig:
    """Resolve default paths and keep explicit overrides in the deployment's user namespace."""
    working_dir = config.working_dir or tpu_config.default_working_dir
    shared_cache_root = config.shared_cache_root or tpu_config.default_shared_cache_root
    remote_root = tpu_config.user_nfs_root or tpu_config.remote_home
    return dataclasses.replace(
        config,
        working_dir=_remote_subdirectory(
            working_dir,
            field_name="working_dir",
            remote_root=remote_root,
        ),
        shared_cache_root=_remote_subdirectory(
            shared_cache_root,
            field_name="shared_cache_root",
            remote_root=remote_root,
        ),
    )


def _tpu_libtpu_default_flags(tpu_family: str) -> tuple[str, ...]:
    """Return the default LIBTPU flags for a TPU family, applying the family's value overrides."""
    value_overrides = _TPU_LIBTPU_FLAG_VALUES_BY_FAMILY.get(tpu_family, {})
    flags = []
    for flag in _TPU_LIBTPU_DEFAULT_FLAGS:
        flag_name = flag.partition("=")[0]
        flags.append(f"{flag_name}={value_overrides[flag_name]}" if flag_name in value_overrides else flag)
    return tuple(flags)


def _configure_tpu_libtpu_args(existing_args: str | None = None, *, tpu_family: str) -> str:
    """Return LIBTPU initialization flags with the TPU family's defaults added exactly once."""
    if existing_args is None:
        existing_args = os.environ.get("LIBTPU_INIT_ARGS", "")
    existing_args = existing_args.strip()
    try:
        existing_tokens = shlex.split(existing_args)
    except ValueError as error:
        raise ValueError(f"Invalid LIBTPU_INIT_ARGS: {error}") from error

    existing_flag_names = {token.partition("=")[0] for token in existing_tokens if token.startswith("--")}
    existing_flag_names.update(
        f"--{flag_name.removeprefix('--no')}"
        for flag_name in tuple(existing_flag_names)
        if flag_name.startswith("--no")
    )
    missing_flags = [
        flag for flag in _tpu_libtpu_default_flags(tpu_family) if flag.partition("=")[0] not in existing_flag_names
    ]
    return " ".join((existing_args, *missing_flags)).strip()


def _job_environment(shared_cache_root: str, *, tpu_family: str, uses_nfs: bool, gcs_bucket: str) -> dict[str, str]:
    """Build cache, regional storage, and TPU runtime settings for the remote command."""
    # JAX writes persistent cache entries only from process 0. An NFS directory is visible to every
    # host, so its entries reach the whole pod; a boot-disk directory is not, which would leave every
    # other host of a multi-host pod cold on each relaunch. Entries are keyed by the jaxlib and libtpu
    # versions, the XLA flags including LIBTPU_INIT_ARGS, the compile options and the topology
    # fingerprint, so one directory per bucket is safe to share across pods and TPU types. The shared
    # GCS cache relies on JAX's default unbounded cache size: a positive jax_compilation_cache_max_size
    # would make every host contend on a SoftFileLock over GCS.
    if uses_nfs:
        jax_compilation_cache_dir = posixpath.join(shared_cache_root, "jax_compilation")
    else:
        jax_compilation_cache_dir = f"gs://{gcs_bucket}/jax_compilation_cache"
    return {
        "OPTIMIST_DATA_HOME": posixpath.join(shared_cache_root, "optimist_assets"),
        "JAX_COMPILATION_CACHE_DIR": jax_compilation_cache_dir,
        # JAX only warns when a cache write fails, which silently recompiles every program on every run.
        "JAX_RAISE_PERSISTENT_CACHE_ERRORS": "true",
        # Keep the RoboCOIN precompute beside the other deployment-specific caches so local-disk
        # space reclamation can distinguish it from disposable data.
        "OPTIMIST_PRECOMPUTE_CACHE_DIR": posixpath.join(shared_cache_root, "robocoin_precompute"),
        "LIBTPU_INIT_ARGS": _configure_tpu_libtpu_args(tpu_family=tpu_family),
        "OPTIMIST_TPU_GCS_BUCKET": gcs_bucket,
        "OPTIMIST_SHARD_ELIGIBILITY_PREFIX": f"gs://{gcs_bucket}/shard_eligibility",
    }


def check_adopt_flags_consistent(
    *, adopt: bool, restart_existing: bool, inspect_only: bool, tpu_name: str | None
) -> None:
    """Fail fast on flag combinations whose intent cannot be honoured.

    Raises:
        ValueError: naming the conflict, before anything is provisioned.
    """
    if adopt and restart_existing:
        raise ValueError(
            "--adopt and --restart-existing are opposites: one attaches to the running job, the other kills "
            "it. Pick the one you mean."
        )
    if inspect_only and tpu_name is None:
        raise ValueError(
            "--inspect-only needs --tpu-name: it asks what is running on a specific pod, and without a name "
            "it would have to find or create one to answer, which is not an inspection."
        )
    if adopt and tpu_name is None:
        raise ValueError(
            "--adopt needs --tpu-name: without one the launcher picks an idle pod, and an idle pod is by "
            "definition not running the job you asked to adopt."
        )


def check_fresh_pod_flags_consistent(*, fresh_pod: bool, tpu_name: str | None, restart_existing: bool) -> None:
    """Fail fast when --fresh-pod is combined with a pinned pod name or a restart.

    A --fresh-pod selection is always reported created=True (see TPUAllocation), and
    run_job takes created=True as proof the pod cannot be running anything, skipping the
    decision path --restart-existing takes effect through. Without this check,
    --restart-existing would be silently ignored rather than doing what it says.

    Raises:
        ValueError: --fresh-pod promises a pod nothing else could be using, so it
            conflicts with anything that presumes an existing pod to act on --
            --tpu-name pins a specific (typically existing) one, and --restart-existing
            has a running job on that pod to kill; honouring either breaks --fresh-pod's
            promise.
    """
    if fresh_pod and tpu_name is not None:
        raise ValueError(
            "--fresh-pod provisions a brand-new pod, but --tpu-name pins an existing one; the launch cannot do "
            "both. Drop one of the two."
        )
    if fresh_pod and restart_existing:
        raise ValueError(
            "--fresh-pod provisions a brand-new pod, so there is nothing running on it yet for "
            "--restart-existing to kill. Drop one of the two."
        )


def check_install_deps_requires_sync_code(*, install_deps: bool, sync_code: bool) -> None:
    """Fail fast when --install-deps is combined with --no-sync-code.

    Dependencies are installed only alongside a code sync: without one, a per-host
    launch skips environment preparation and a shared-NFS launch only repairs a
    missing interpreter. `decide_venv_action` relies on this check to exclude
    ``force_install`` without ``sync_code``.

    Raises:
        ValueError: when install_deps is set and sync_code is disabled.
    """
    if install_deps and not sync_code:
        raise ValueError(
            "--install-deps requires code sync, but --no-sync-code is set; dependencies are "
            "installed only alongside a code sync. Drop --no-sync-code (or drop --install-deps)."
        )


VenvHealth = Literal["usable", "missing_interpreter", "broken", "absent"]
VenvAction = Literal["skip", "install", "repair_interpreter", "refuse"]

# Job launches record themselves here on the shared working dir (see `JobRunner.start_job`)
# so a later launch can tell which pods are executing out of the venv before touching it.
ACTIVE_JOBS_DIRNAME = ".tpu_active_jobs"


def decide_venv_action(*, venv_health: VenvHealth, force_install: bool, sync_code: bool) -> VenvAction:
    """Select dependency setup for the shared ``<working_dir>/.venv``.

    A broken interpreter is refused even with ``force_install`` (``--install-deps``).
    Otherwise that flag requests a sync; without it, a usable venv is retained, a
    dangling interpreter is repaired through the pod-local uv installation, and an absent
    venv is installed only when ``sync_code`` is set and refused otherwise.

    The repair runs even without a code sync: left alone, the job's ``uv run`` on every
    worker of a fresh pod would recreate the shared venv under other pods' running jobs.
    ``force_install`` without ``sync_code`` is rejected earlier by
    `check_install_deps_requires_sync_code`.
    """
    if force_install:
        return "refuse" if venv_health == "broken" else "install"
    if venv_health == "usable":
        return "skip"
    if venv_health == "absent":
        return "install" if sync_code else "refuse"
    if venv_health == "missing_interpreter":
        return "repair_interpreter"
    return "refuse"


def parse_venv_health(stdout: str) -> VenvHealth | None:
    """Recognize a health-state substring, or None when the probe printed none (e.g. its SSH connection failed)."""
    for health in ("usable", "missing_interpreter", "broken", "absent"):
        if health in stdout:
            return health
    return None


def _tpu_venv_health(tpu_name: str, zone: str, project: str, working_dir: str, *, ssh_user: str | None) -> VenvHealth:
    """Probe the shared venv's interpreter on worker 0.

    A shared venv can point to a uv-managed interpreter under pod-local ``$HOME``.
    ``missing_interpreter`` means that target is absent on this worker; ``broken``
    means the target exists but cannot execute Python. Other workers are not probed.

    Raises:
        RuntimeError: If three probes, 10 s apart, all print no state (e.g. SSH fails). Reading
            that as ``absent`` would rebuild a shared venv that other pods are running from.
    """
    venv = f"{working_dir}/.venv"
    probe_command = (
        f"if [ ! -d {venv} ]; then echo absent; "
        f"elif {venv}/bin/python -c '' 2>/dev/null; then echo usable; "
        f'elif [ ! -e "$(readlink -f {venv}/bin/python)" ]; then echo missing_interpreter; '
        f"else echo broken; fi"
    )
    num_attempts = 3
    retry_delay_seconds = 10
    for attempt in range(1, num_attempts + 1):
        result = ssh_command(
            tpu_name,
            zone,
            probe_command,
            project=project,
            worker="0",
            check=False,
            ssh_user=ssh_user,
        )
        venv_health = parse_venv_health(result.stdout)
        if venv_health is not None:
            return venv_health
        logger.warning(
            "Venv probe %d/%d on TPU %s printed no state (exit %s): %s",
            attempt,
            num_attempts,
            tpu_name,
            result.returncode,
            (result.stderr or "").strip()[-300:],
        )
        if attempt < num_attempts:
            time.sleep(retry_delay_seconds)
    raise RuntimeError(f"Could not probe the shared venv at {venv} on worker 0 of TPU {tpu_name}.")


def parse_venv_python_version(pyvenv_cfg: str) -> str:
    """Return the ``version_info`` a venv's ``pyvenv.cfg`` records, e.g. ``3.12``."""
    for line in pyvenv_cfg.splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "version_info":
            return value.strip()
    raise ValueError("pyvenv.cfg has no version_info line; cannot tell which interpreter the venv needs.")


def _repair_missing_venv_interpreter(
    tpu_name: str, zone: str, project: str, working_dir: str, *, ssh_user: str | None
) -> None:
    """Install the venv's interpreter on every worker, then re-probe worker 0.

    Leaves the venv directory untouched. Raises if the venv still does not run afterwards
    rather than falling back to a rebuild.
    """
    config_result = ssh_command(
        tpu_name,
        zone,
        f"cat {working_dir}/.venv/pyvenv.cfg",
        project=project,
        worker="0",
        ssh_user=ssh_user,
    )
    version = parse_venv_python_version(config_result.stdout)
    logger.info(
        "Installing Python %s on every worker of %s for the shared venv at %s/.venv", version, tpu_name, working_dir
    )
    ssh_command(
        tpu_name,
        zone,
        f"~/.local/bin/uv python install {version}",
        project=project,
        worker="all",
        ssh_user=ssh_user,
    )
    health = _tpu_venv_health(tpu_name, zone, project, working_dir, ssh_user=ssh_user)
    if health != "usable":
        raise RuntimeError(
            f"The shared venv at {working_dir}/.venv still reports {health!r} after installing Python {version} "
            f"on {tpu_name}. Not rebuilding it: other pods may be training from it. Inspect "
            f"`readlink -f {working_dir}/.venv/bin/python` on the pod, or launch on a deployment with a per-host "
            "working dir."
        )


def parse_active_job_markers(listing: str) -> dict[str, str]:
    """Parse ``<tpu_name>\t<zone>`` lines from the active-job registry into a mapping."""
    markers: dict[str, str] = {}
    for line in listing.splitlines():
        name, separator, zone = line.strip().partition("\t")
        if separator and name and zone:
            markers[name] = zone
    return markers


def _other_pods_with_live_jobs(
    tpu_name: str, zone: str, project: str, working_dir: str, *, ssh_user: str | None
) -> list[str]:
    """Return registered pods that report a live ``job`` tmux session on any worker.

    Registry files at ``<working_dir>/.tpu_active_jobs/<tpu>`` hold each pod's zone.
    Probes without a running-session sentinel are excluded, including SSH failures
    returned with a nonzero status. A probe timeout propagates to the caller.
    """
    listing = ssh_command(
        tpu_name,
        zone,
        f"for f in {working_dir}/{ACTIVE_JOBS_DIRNAME}/*; do "
        '[ -f "$f" ] && printf "%s\t%s\n" "$(basename "$f")" "$(cat "$f")"; done',
        project=project,
        worker="0",
        check=False,
        ssh_user=ssh_user,
    )
    live: list[str] = []
    for other_name, other_zone in parse_active_job_markers(listing.stdout).items():
        if other_name == tpu_name:
            continue
        probe = ssh_command(
            other_name,
            other_zone,
            "tmux has-session -t job 2>/dev/null && echo TPU_JOB_SESSION_RUNNING || echo TPU_JOB_SESSION_STOPPED",
            project=project,
            worker="all",
            check=False,
            timeout=120,
            ssh_user=ssh_user,
        )
        if "TPU_JOB_SESSION_RUNNING" in probe.stdout:
            live.append(f"{other_name} ({other_zone})")
    return live


def _assert_shared_venv_not_in_use(
    tpu_name: str, zone: str, project: str, working_dir: str, *, ssh_user: str | None, force: bool
) -> None:
    """Refuse dependency sync when another registered pod reports a live job, unless forced."""
    live = _other_pods_with_live_jobs(tpu_name, zone, project, working_dir, ssh_user=ssh_user)
    if not live:
        return
    message = (
        f"Refusing to modify the shared venv at {working_dir}/.venv: pods with a live job on this working dir: "
        f"{', '.join(live)}. A `uv sync` swaps their Python out from under them. Wait for them, launch on a "
        "per-host working dir, or pass --force-shared-venv-install if they are known to be done with it."
    )
    if force:
        logger.warning("%s (--force-shared-venv-install set; proceeding)", message)
        return
    raise RuntimeError(message)


def retry_lap_config(config: TPUJobConfig) -> TPUJobConfig:
    """The config for a lap that follows this launcher recreating the pod.

    --adopt describes the pod the launcher ARRIVES at: attach to whatever is already
    running there rather than starting a second copy. Once this launcher has driven a
    preemption retry, the pod it just recreated is empty by construction and the run is
    its own to start. Carrying --adopt into that lap makes it refuse with "nothing to
    adopt" and exit -- leaving a freshly provisioned spot pod billing with no job on it
    and nothing supervising the run it was told to keep alive.
    """
    return dataclasses.replace(config, adopt=False)


def _owner_is_ours(tpu_name: str, tpu_config: TPUConfigWithType) -> bool | None:
    """Whether the pod name parses to this deployment's owner.

    None for a name that does not parse at all, which the adoption decision treats the
    same as a foreign owner: both are an absence of proof that the pod is ours.
    """
    parsed = parse_pod_name(tpu_name)
    return None if parsed is None else parsed.owner == tpu_config.resource_owner


def _decide_for_pod(runner: JobRunner, config: TPUJobConfig, tpu_config: TPUConfigWithType):
    """Observe the pod once and turn that into an action."""
    assert config.working_dir is not None
    observation = runner.observe()
    decision = decide_adoption(
        tpu_state=observation.tpu_state,
        owner_is_ours=_owner_is_ours(runner.tpu_name, tpu_config),
        session_running=observation.session_running,
        manifest=observation.manifest,
        working_dir=config.working_dir,
        command=config.command,
        adopt=config.adopt,
        restart_existing=config.restart_existing,
        allow_foreign_pod=config.allow_foreign_pod,
    )
    return observation, decision


def inspect_pod(config: TPUJobConfig, tpu_config: TPUConfigWithType) -> int:
    """Report what is running on a pod and exit, changing nothing.

    Deliberately does NOT go through find_or_create_tpu: that waits for the pod to become
    ready, which for a dead pod means blocking for the full --wait-timeout (a day, by
    default) before answering a question that the API can answer immediately.
    """
    assert config.tpu_name is not None
    assert config.working_dir is not None
    runner = JobRunner(
        config.tpu_name,
        tpu_config.zone,
        tpu_config.project,
        config.working_dir,
        num_workers=get_worker_count(config.tpu_type),
        ssh_user=tpu_config.ssh_user,
    )
    observation, decision = _decide_for_pod(runner, config, tpu_config)

    liveness = {True: "a job is running", False: "no job is running", None: "unreachable"}[observation.session_running]
    logger.info("TPU %s: state=%s, %s", config.tpu_name, observation.tpu_state, liveness)
    if observation.manifest is not None:
        manifest = observation.manifest
        logger.info("  running since %s, launched from %s", manifest.started_at, manifest.launcher_host)
        logger.info("  working dir:  %s", manifest.working_dir)
        logger.info("  command:      %s", manifest.command)
    elif observation.session_running:
        logger.info("  the running job left no manifest, so it cannot be identified")
    logger.info("Against this launch, the action would be: %s -- %s", decision.action, decision.reason)
    return 0


def find_or_create_tpu(config: TPUJobConfig) -> TPUAllocation:
    """Return a ready TPU matching ``config``, provisioning one if necessary."""
    tpu_config = get_tpu_config(config.tpu_type, user=config.user, profile=config.tpu_profile)
    created = False
    if config.tpu_name:
        tpu_name = config.tpu_name
        if named_tpu_exists(tpu_name, tpu_config.zone, tpu_config.project):
            if config.retry_on_preemption and is_tpu_preempted(
                tpu_name,
                tpu_config.zone,
                tpu_config.project,
            ):
                logger.warning("Specified TPU %s is service-suspended; recreating it", tpu_name)
                if not recreate_tpu(
                    tpu_name,
                    config.tpu_type,
                    timeout=config.wait_timeout,
                    user=config.user,
                    spot=config.spot,
                    profile=config.tpu_profile,
                    allow_foreign_pod=config.allow_foreign_pod,
                ):
                    raise RuntimeError(f"Failed to recreate service-suspended TPU {tpu_name}")
                created = True
            else:
                logger.info("Using existing specified TPU: %s", tpu_name)
        else:
            logger.info("Specified TPU %s does not exist; creating it", tpu_name)
            create_named_tpu(
                tpu_name,
                config.tpu_type,
                user=config.user,
                spot=config.spot,
                profile=config.tpu_profile,
            )
            created = True
    elif config.fresh_pod:
        # The idle-pod search is skipped entirely, not merely filtered: its
        # availability probe cannot tell a free pod from a sibling launch's pod
        # that is still mid-setup, so a launch that must own its pod outright
        # never goes shopping.
        logger.info("--fresh-pod set; provisioning a new %s TPU", config.tpu_type)
        tpu_name = create_tpu(
            config.tpu_type,
            user=config.user,
            spot=config.spot,
            profile=config.tpu_profile,
        )
        created = True
    else:
        logger.info("Looking for an available %s TPU", config.tpu_type)
        tpu_name = find_available_tpu(
            config.tpu_type,
            user=config.user,
            spot=config.spot,
            profile=config.tpu_profile,
        )
        if tpu_name is None:
            logger.info("No available TPU found; creating one")
            tpu_name = create_tpu(
                config.tpu_type,
                user=config.user,
                spot=config.spot,
                profile=config.tpu_profile,
            )
            created = True

    logger.info("Waiting for TPU %s to become ready", tpu_name)
    if not wait_for_tpu_ready(
        tpu_name,
        tpu_config.zone,
        tpu_config.project,
        timeout=config.wait_timeout,
    ):
        raise RuntimeError(f"TPU {tpu_name} did not become ready within {config.wait_timeout}s")
    return TPUAllocation(name=tpu_name, config=tpu_config, created=created)


def _ensure_tpu_setup(
    config: TPUJobConfig,
    tpu_config: TPUConfigWithType,
    tpu_name: str,
    num_workers: int,
    notifier: SlackNotifier,
    *,
    adopted: bool,
) -> bool:
    """Verify or provision TPU host setup, recreating unreachable pods only with approval."""
    if adopted:
        # The running job already proves the pod is set up; re-verifying would only
        # burn an all-worker SSH round trip confirming what is already known.
        return True

    setup_result = verify_setup(
        tpu_name,
        tpu_config,
        timeout=config.setup_verification_timeout,
        num_workers=num_workers,
    )
    needs_setup = not setup_result.success if isinstance(setup_result, SetupVerificationResult) else not setup_result
    if isinstance(setup_result, SetupVerificationResult) and setup_result.unreachable_workers:
        unreachable_workers = setup_result.unreachable_workers
        logger.error("TPU %s has unreachable workers: %s", tpu_name, unreachable_workers)
        print(f"\n{'=' * 60}")
        print(f"ERROR: Workers {unreachable_workers} are unreachable on TPU {tpu_name}")
        print(f"{'=' * 60}")

        # Settle whether this pod may be destroyed at all before OFFERING to destroy
        # it. Asking a question whose "yes" the gate would reject is bad enough
        # interactively; on the non-interactive path below the answer is auto-"yes",
        # so a refusal would otherwise surface as a traceback out of a provisioning
        # flow rather than as a decision.
        try:
            check_pod_may_be_recreated(tpu_name, tpu_config, allow_foreign_pod=config.allow_foreign_pod)
        except PodDestructionRefusedError as refusal:
            logger.error("TPU %s has unreachable workers but may not be recreated: %s", tpu_name, refusal)
            notifier.notify_error(tpu_name, f"Unreachable workers, and refusing to recreate: {refusal}", config.command)
            return False

        if sys.stdin.isatty():
            confirmed = input("Do you want to recreate the TPU pod? [y/N]: ").strip().lower() in {"y", "yes"}
        else:
            # The destruction gate above already restricts this to a provably-ours spot
            # pod, which is what lets an unattended launcher self-heal overnight
            # without a human there to answer a prompt.
            logger.warning("Non-interactive stdin; the destruction gate passed, auto-recreating TPU pod")
            confirmed = True
        if not confirmed:
            logger.info("TPU recreation was not authorized")
            notifier.notify_error(
                tpu_name,
                f"Workers {unreachable_workers} are unreachable; recreation was not authorized",
                config.command,
            )
            return False
        try:
            recreated = recreate_tpu(
                tpu_name,
                config.tpu_type,
                timeout=config.wait_timeout,
                user=config.user,
                spot=config.spot,
                profile=config.tpu_profile,
                allow_foreign_pod=config.allow_foreign_pod,
            )
        except PodDestructionRefusedError as refusal:
            logger.error("Refusing to recreate TPU %s: %s", tpu_name, refusal)
            notifier.notify_error(tpu_name, f"Refusing to recreate: {refusal}", config.command)
            return False
        if not recreated:
            logger.error("Failed to recreate TPU %s", tpu_name)
            notifier.notify_error(tpu_name, "TPU recreation failed", config.command)
            return False
        needs_setup = True

    if not needs_setup:
        return True

    logger.info("Setting up TPU %s", tpu_name)
    try:
        setup_tpu(tpu_name, tpu_config)
    except Exception as error:
        logger.error("Failed to set up TPU: %s", error)
        notifier.notify_error(tpu_name, f"Setup failed: {error}", config.command)
        return False
    return True


def _prepare_shared_venv(config: TPUJobConfig, tpu_config: TPUConfigWithType, tpu_name: str) -> None:
    """Probe the shared-NFS venv on worker 0 and apply `decide_venv_action`.

    Raises:
        RuntimeError: when the action is "refuse", i.e. the venv is absent under
            --no-sync-code or its interpreter exists but does not run.
    """
    assert config.working_dir is not None
    venv_health = _tpu_venv_health(
        tpu_name, tpu_config.zone, tpu_config.project, config.working_dir, ssh_user=tpu_config.ssh_user
    )
    venv_action = decide_venv_action(
        venv_health=venv_health, force_install=config.install_deps, sync_code=config.sync_code
    )
    if venv_action == "refuse":
        if venv_health == "absent":
            raise RuntimeError(
                f"There is no venv at {config.working_dir}/.venv and --no-sync-code forbids installing one. "
                "Relaunch without --no-sync-code so the launcher installs it."
            )
        raise RuntimeError(
            f"The venv at {config.working_dir}/.venv has an interpreter that exists but does not run on "
            f"{tpu_name}. The launcher refuses to rebuild a broken shared venv because another pod may "
            "be executing out of it. Confirm no pod is using it, then rebuild it by hand "
            f"(`rm -rf {config.working_dir}/.venv` on the pod and relaunch with --install-deps)."
        )
    if venv_action == "repair_interpreter":
        _repair_missing_venv_interpreter(
            tpu_name, tpu_config.zone, tpu_config.project, config.working_dir, ssh_user=tpu_config.ssh_user
        )
    elif venv_action == "install":
        _assert_shared_venv_not_in_use(
            tpu_name,
            tpu_config.zone,
            tpu_config.project,
            config.working_dir,
            ssh_user=tpu_config.ssh_user,
            force=config.force_shared_venv_install,
        )
        logger.info(
            "Installing dependencies on TPU %s (venv_health=%s, forced=%s)",
            tpu_name,
            venv_health,
            config.install_deps,
        )
        install_deps(
            tpu_name,
            tpu_config.zone,
            config.working_dir,
            tpu_config.project,
            ssh_user=tpu_config.ssh_user,
            shared_filesystem=True,
        )
    else:
        logger.info("Existing venv at %s/.venv; skipping dependency install", config.working_dir)


def _mounted_filesystem_source(mount_path: str) -> str | None:
    """The source of the filesystem mounted at ``mount_path`` on this machine (``<server>:<export>`` for NFS).

    None when nothing is mounted there or the machine has no ``/proc/mounts``.
    """
    mounts = Path("/proc/mounts")
    if not mounts.exists():
        return None
    source = None
    # A later line for the same mount point is a mount stacked over the earlier one.
    for line in mounts.read_text().splitlines():
        line_source, mount_point, *_ = line.split()
        if mount_point == mount_path:
            source = line_source
    return source


def _checkout_is_shared_working_dir(config: TPUJobConfig, tpu_config: TPUConfigWithType) -> bool:
    """Whether the checkout being launched is the pod's shared working dir itself, leaving nothing to copy.

    That is the case for a launcher handed to the supervisor pod. Equal paths alone do not show it: deployments mount
    different NFS exports at the same mount path, so this machine must also mount the deployment's export there.
    """
    if not tpu_config.uses_nfs or posixpath.normpath(config.local_code_dir) != config.working_dir:
        return False
    assert tpu_config.nfs_mount_path is not None
    return _mounted_filesystem_source(tpu_config.nfs_mount_path) == tpu_config.nfs_server


def _sync_checkout(
    config: TPUJobConfig, tpu_name: str, tpu_config: TPUConfigWithType, *, per_host: bool, num_workers: int
) -> None:
    """Copy ``config.local_code_dir`` into ``config.working_dir`` on the pod with rsync.

    A per-host working dir is written on each of the ``num_workers`` workers, a shared one through worker 0.
    """
    assert config.working_dir is not None
    sync_code(
        config.local_code_dir,
        tpu_name,
        tpu_config.zone,
        config.working_dir,
        tpu_config.project,
        ssh_user=tpu_config.ssh_user,
        workers=tuple(range(num_workers)) if per_host else (0,),
    )


def _prepare_remote_environment(
    config: TPUJobConfig,
    tpu_config: TPUConfigWithType,
    tpu_name: str,
    num_workers: int,
    notifier: SlackNotifier,
) -> bool:
    """Synchronize the checkout and Python environment.

    Lingering is first enabled on every worker (see `keep_shared_memory_across_logouts`), whatever
    else is synced. With ``--no-sync-code`` a per-host working dir is left untouched. A shared-NFS
    working dir still needs a venv probe and may need interpreter repair on a fresh pod.
    With sync on, only the checkout is skipped when launching from the shared working
    dir itself (see `_checkout_is_shared_working_dir`).
    """
    try:
        keep_shared_memory_across_logouts(tpu_name, tpu_config)
        # A per-host working dir (no NFS export) lives on each host's own boot disk, so
        # code and the venv must exist on every host.
        per_host = not tpu_config.uses_nfs
        if not config.sync_code and per_host:
            return True
        assert config.working_dir is not None

        logger.info("Preparing the remote environment on TPU %s", tpu_name)
        if config.sync_code and not _checkout_is_shared_working_dir(config, tpu_config):
            _sync_checkout(config, tpu_name, tpu_config, per_host=per_host, num_workers=num_workers)
        if per_host:
            # A venv on each host's boot disk never survives pod recreation, so it is
            # installed on every code-syncing launch (uv sync is idempotent and near-free
            # when the venv is already current).
            logger.info("Per-host working dir: installing dependencies on all %d workers", num_workers)
            install_deps(
                tpu_name,
                tpu_config.zone,
                config.working_dir,
                tpu_config.project,
                ssh_user=tpu_config.ssh_user,
                shared_filesystem=False,
            )
        else:
            _prepare_shared_venv(config, tpu_config, tpu_name)
    except Exception as error:
        logger.error("Failed to prepare the remote environment: %s", error)
        notifier.notify_error(tpu_name, f"Remote environment preparation failed: {error}", config.command)
        return False
    return True


def _validate_and_resolve_launch(config: TPUJobConfig) -> tuple[TPUConfigWithType, TPUJobConfig]:
    """Check a launch before anything is provisioned.

    Returns:
        The deployment the launch names and the config with its remote paths resolved for it.

    Raises:
        ValueError: If the configuration is invalid.
    """
    initial_tpu_config = get_tpu_config(config.tpu_type, user=config.user, profile=config.tpu_profile)
    _validate_retry_command(config.command, retry_on_preemption=config.retry_on_preemption)
    _validate_retry_pod_name(config.tpu_name, retry_on_preemption=config.retry_on_preemption)
    check_install_deps_requires_sync_code(install_deps=config.install_deps, sync_code=config.sync_code)
    check_adopt_flags_consistent(
        adopt=config.adopt,
        restart_existing=config.restart_existing,
        inspect_only=config.inspect_only,
        tpu_name=config.tpu_name,
    )
    check_fresh_pod_flags_consistent(
        fresh_pod=config.fresh_pod, tpu_name=config.tpu_name, restart_existing=config.restart_existing
    )
    initial_attempt_config = _resolve_remote_paths(config, initial_tpu_config)
    check_bucket_region_matches_zone(initial_tpu_config)
    return initial_tpu_config, initial_attempt_config


# =============================================================================
# Handing the launcher to the user's supervisor pod
# =============================================================================

# A launcher is one Python process, a few short-lived gcloud calls and one ssh per mirrored worker.
_SUPERVISOR_MEMORY_LIMIT = "4G"
_SUPERVISOR_RUNNING_MARKER = "TPU_LAUNCHER_RUNNING"
_SUPERVISOR_STARTUP_GRACE_SECONDS = 5


def supervisor_tpu_for(config: TPUJobConfig) -> str | None:
    """The pod that should run this launch's launcher, or None when it runs here.

    A launcher watches its job for as long as the job runs, so a user with a supervisor
    pod gets it started there instead of on the machine that typed the command.
    --inspect-only answers and exits, so it stays here. An unregistered user also yields
    None, and `run_job` reports it.
    """
    if config.supervise_from_here or config.inspect_only or config.user not in TPU_USERS:
        return None
    return TPU_USERS[config.user].supervisor_tpu


def launcher_arguments(config: TPUJobConfig) -> list[str]:
    """Command-line arguments that parse back to `config`.

    A field equal to its plain default is omitted; required fields and fields with a default factory are always
    written. Plain ``bool`` fields become ``--flag``/``--no-flag`` and every other value its ``str()``, which tyro
    parses back for the field types `TPUJobConfig` has (``bool | None`` included, as ``True``/``False``).
    """
    arguments: list[str] = []
    for field in dataclasses.fields(config):
        value = getattr(config, field.name)
        if field.default is not dataclasses.MISSING and value == field.default:
            continue
        flag_name = field.name.replace("_", "-")
        if field.type is bool:
            arguments.append(f"--{flag_name}" if value else f"--no-{flag_name}")
        else:
            arguments.extend([f"--{flag_name}", str(value)])
    return arguments


def supervisor_start_command(
    *, unit_name: str, working_dir: str, fallback_python: str, arguments: list[str], log_path: str
) -> str:
    """Shell command that starts the launcher on the supervisor pod and reports whether it is still up shortly after.

    The launcher runs as a transient systemd service rather than in a tmux session: it
    outlives the SSH session that started it, it has a hard memory limit and is the
    kernel's first choice when memory runs out (the supervisor pod may be training), and
    it cannot be mistaken for the `job` tmux session launchers probe pods for. The
    interpreter is the working dir's venv, or ``fallback_python`` when that venv has no
    interpreter that runs here (it may not exist yet, and the launcher prepares it on the
    target pod); either way `optimist` is imported from the working dir. Starting is
    followed by `;` and not `&&` because `gcloud compute tpus tpu-vm ssh` itself reruns
    the whole remote command when ssh exits 255, even after the first run got through:
    the rerun's `systemd-run` then fails on the existing unit, and the check still
    reports it running.
    """
    quoted_working_dir = shlex.quote(working_dir)
    quoted_unit_name = shlex.quote(unit_name)
    quoted_log_path = shlex.quote(log_path)
    launch = (
        f"cd {quoted_working_dir} && python={quoted_working_dir}/.venv/bin/python && "
        f'if [ ! -x "$python" ]; then python={shlex.quote(fallback_python)}; fi && '
        f'PYTHONPATH={quoted_working_dir}/src exec "$python" scripts/run_on_tpu.py {shlex.join(arguments)} '
        f">> {quoted_log_path} 2>&1"
    )
    start_unit = (
        f"mkdir -p {shlex.quote(posixpath.dirname(log_path))} && "
        f"sudo systemd-run --quiet --collect --unit={quoted_unit_name} --uid=$(id -u) --gid=$(id -g) "
        f"-p MemoryMax={_SUPERVISOR_MEMORY_LIMIT} -p MemorySwapMax=0 -p OOMScoreAdjust=1000 "
        f"bash -lc {shlex.quote(launch)}"
    )
    report_whether_running = (
        f"if systemctl is-active --quiet {quoted_unit_name}; then echo {_SUPERVISOR_RUNNING_MARKER}; "
        f"else tail -n 40 {quoted_log_path}; fi"
    )
    return f"{start_unit}; sleep {_SUPERVISOR_STARTUP_GRACE_SECONDS}; {report_whether_running}"


def hand_off_to_supervisor(config: TPUJobConfig, supervisor_tpu: str) -> int:
    """Start this launch's launcher on the supervisor pod as a systemd service and return once it is running there.

    Unless --no-sync-code or --adopt is given, the checkout is first synchronized from here
    into the shared working dir through the supervisor pod, so the launcher there runs the
    code being launched. Returns ``0`` once it is running, ``2`` for an invalid launch and ``1`` when
    it could not be started; nothing falls back to supervising from this machine.
    """
    try:
        tpu_config, resolved_config = _validate_and_resolve_launch(config)
        supervisor_config = get_tpu_config(infer_tpu_type_from_name(supervisor_tpu), user=config.user)
        shares_export = tpu_config.uses_nfs and (tpu_config.nfs_server, tpu_config.nfs_mount_path) == (
            supervisor_config.nfs_server,
            supervisor_config.nfs_mount_path,
        )
        if not shares_export:
            raise ValueError(
                f"this launch's working dir is not on the NFS export that supervisor pod {supervisor_tpu} mounts, "
                "so its launcher cannot run there. Pass --supervise-from-here on a machine that stays up."
            )
    except ValueError as error:
        logger.error("Invalid TPU job configuration: %s", error)
        return 2
    working_dir = resolved_config.working_dir
    assert working_dir is not None

    # The random suffix keeps launches of one shape started within the same second from sharing a unit: the second
    # `systemd-run` would fail and the start check would then report the first launch's unit as its own.
    started_at = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%d-%H%M%S")
    label = f"{config.tpu_name or config.tpu_type}-{started_at}-{secrets.token_hex(3)}"
    unit_name = f"tpu-launcher-{label}"
    log_path = f"{working_dir}/.tpu_launcher_logs/{label}.log"
    # With the checkout being the working dir, the launcher there does not synchronize the working dir onto itself.
    supervised_config = dataclasses.replace(
        config, supervise_from_here=True, working_dir=working_dir, local_code_dir=working_dir
    )
    try:
        # An adopted job runs out of the working dir, and code it imports later must stay the code it started with.
        if config.sync_code and not config.adopt:
            _sync_checkout(resolved_config, supervisor_tpu, supervisor_config, per_host=False, num_workers=1)
        start_result = ssh_command(
            supervisor_tpu,
            supervisor_config.zone,
            supervisor_start_command(
                unit_name=unit_name,
                working_dir=working_dir,
                fallback_python=f"{supervisor_config.default_working_dir}/.venv/bin/python",
                arguments=launcher_arguments(supervised_config),
                log_path=log_path,
            ),
            project=supervisor_config.project,
            worker="0",
            check=False,
            timeout=600,
            ssh_user=supervisor_config.ssh_user,
        )
    except (subprocess.SubprocessError, OSError, RuntimeError) as error:
        logger.error("Could not start the launcher on supervisor pod %s: %s", supervisor_tpu, error)
        return 1
    if _SUPERVISOR_RUNNING_MARKER not in start_result.stdout:
        logger.error(
            "The launcher did not stay up on supervisor pod %s. Its output:\n%s\n%s",
            supervisor_tpu,
            start_result.stdout,
            start_result.stderr,
        )
        return 1

    logger.info("The launcher is running on %s (worker 0) as systemd unit %s", supervisor_tpu, unit_name)
    logger.info("Its log, on that pod: %s", log_path)
    logger.info("To stop the launcher there (the job keeps running): sudo systemctl stop %s", unit_name)
    return 0


def run_job(config: TPUJobConfig) -> int:
    """Run a TPU job and return a CLI exit code.

    Returns the remote exit code after a launched job fails, ``1`` for launcher
    or lifecycle failures, and ``2`` for invalid launch configuration.
    """
    try:
        initial_tpu_config, initial_attempt_config = _validate_and_resolve_launch(config)
    except ValueError as error:
        logger.error("Invalid TPU job configuration: %s", error)
        return 2

    if config.inspect_only:
        return inspect_pod(initial_attempt_config, initial_tpu_config)

    notifier = SlackNotifier()

    retry_count = 0
    requested_tpu_name = config.tpu_name
    while True:
        allocation_request = dataclasses.replace(config, tpu_name=requested_tpu_name)
        try:
            allocation = find_or_create_tpu(allocation_request)
        except Exception as error:
            logger.error("Failed to find or create TPU: %s", error)
            notifier.notify_error("N/A", str(error), config.command)
            return 1
        tpu_name = allocation.name
        tpu_config = allocation.config
        try:
            attempt_config = _resolve_remote_paths(config, tpu_config)
            check_bucket_region_matches_zone(tpu_config)
        except ValueError as error:
            logger.error(
                "TPU %s in %s is incompatible with the job configuration: %s", tpu_name, tpu_config.zone, error
            )
            notifier.notify_error(tpu_name, str(error), config.command)
            return 2
        assert attempt_config.working_dir is not None
        assert attempt_config.shared_cache_root is not None
        job_environment = _job_environment(
            attempt_config.shared_cache_root,
            tpu_family=tpu_config.family,
            uses_nfs=tpu_config.uses_nfs,
            gcs_bucket=tpu_config.gcs_bucket,
        )
        logger.info(
            "Using TPU %s in %s with caches under %s (OPTIMIST_DATA_HOME=%s, JAX_COMPILATION_CACHE_DIR=%s)",
            tpu_name,
            tpu_config.zone,
            attempt_config.shared_cache_root,
            job_environment["OPTIMIST_DATA_HOME"],
            job_environment["JAX_COMPILATION_CACHE_DIR"],
        )

        num_workers = get_worker_count(config.tpu_type)
        runner = JobRunner(
            tpu_name,
            tpu_config.zone,
            tpu_config.project,
            attempt_config.working_dir,
            notifier,
            num_workers=num_workers,
            ssh_user=tpu_config.ssh_user,
        )

        # A pod we just created (or just recreated) cannot be running anything, and
        # would refuse the observation probe anyway: it reports READY before SSH is up,
        # so the probe would time out and its unreachability would be read as "do not
        # touch this pod".
        adopted = False
        observation = None
        if allocation.created:
            # Belt-and-braces: --adopt requires --tpu-name (so a pod it names is never
            # freshly created by THIS launch), and a retry lap clears the flag via
            # retry_lap_config. Kept because the cost of the unguarded case is silently
            # starting a brand-new run for someone who asked to attach to an existing one.
            if config.adopt:
                logger.error(
                    "--adopt was requested but TPU %s is newly provisioned, so there is nothing to adopt", tpu_name
                )
                notifier.notify_error(tpu_name, "--adopt requested but the pod is newly provisioned", config.command)
                return 1
        else:
            observation, decision = _decide_for_pod(runner, attempt_config, tpu_config)
            if decision.action == "refuse":
                logger.error("Refusing to act on TPU %s: %s", tpu_name, decision.reason)
                notifier.notify_error(tpu_name, f"Refusing to act: {decision.reason}", config.command)
                return 1
            if decision.action == "monitor":
                assert observation.manifest is not None
                runner.adopt_running_job(observation.manifest)
                adopted = True
            elif config.restart_existing:
                logger.info("Checking for a matching launcher session to stop on TPU %s", tpu_name)
                runner.kill_job()

        if not _ensure_tpu_setup(attempt_config, tpu_config, tpu_name, num_workers, notifier, adopted=adopted):
            if config.retry_on_preemption and is_tpu_preempted(tpu_name, tpu_config.zone, tpu_config.project):
                retry_count += 1
                notifier.notify_preemption(tpu_name, config.command, retry_count)
                requested_tpu_name = tpu_name
                config = retry_lap_config(config)
                logger.info("TPU disappeared during setup; rerunning the allocation path (attempt %s)", retry_count)
                continue
            return 1
        if not adopted and not _prepare_remote_environment(attempt_config, tpu_config, tpu_name, num_workers, notifier):
            if config.retry_on_preemption and is_tpu_preempted(tpu_name, tpu_config.zone, tpu_config.project):
                retry_count += 1
                notifier.notify_preemption(tpu_name, config.command, retry_count)
                requested_tpu_name = tpu_name
                config = retry_lap_config(config)
                logger.info(
                    "TPU disappeared during environment preparation; rerunning the allocation path (attempt %s)",
                    retry_count,
                )
                continue
            return 1

        # An adopted job started before this launcher existed, so timing it from here
        # would report a fraction of its real runtime -- and that number is what the
        # completion notification carries. The manifest records when it actually began.
        if adopted:
            assert observation is not None
            assert observation.manifest is not None
            start_time = datetime.datetime.fromisoformat(observation.manifest.started_at).timestamp()
        else:
            start_time = time.time()

        if not adopted:
            try:
                if tpu_config.uses_nfs:
                    runner.share_compilation_cache(job_environment["JAX_COMPILATION_CACHE_DIR"])
                runner.start_job(config.command, environment=job_environment)
            except Exception as error:
                logger.error("Failed to start job: %s", error)
                notifier.notify_error(tpu_name, f"Failed to start job: {error}", config.command)
                if config.retry_on_preemption and is_tpu_preempted(tpu_name, tpu_config.zone, tpu_config.project):
                    retry_count += 1
                    notifier.notify_preemption(tpu_name, config.command, retry_count)
                    requested_tpu_name = tpu_name
                    config = retry_lap_config(config)
                    logger.info(
                        "TPU disappeared while starting the job; rerunning the allocation path (attempt %s)",
                        retry_count,
                    )
                    continue
                return 1
            notifier.notify_started(tpu_name, config.tpu_type, config.command)

        if runner.create_local_tmux_session():
            logger.info("Attach locally with: %s", runner.local_attach_command)

        try:
            status = runner.monitor_job(poll_interval=config.poll_interval)
            duration = time.time() - start_time

            if status.state == "completed":
                notifier.notify_completion(tpu_name, config.command, duration, success=True)
                logger.info("Job completed successfully in %s", _format_duration(duration))
                return 0

            # Both states mean the pod is CONFIRMED gone, which is what separates them
            # from a poll that simply could not reach it: the monitor never returns either
            # on an unreadable state, so reaching here is always evidence, never a guess.
            if status.state in ("preempted", "vanished"):
                # Decide whether this pod may be destroyed BEFORE the retry decision: a
                # retry defers the actual delete+recreate to find_or_create_tpu's own
                # gated recreate_tpu call, and the no-retry path below deletes directly,
                # so a refusal here has to stop both rather than only one of them.
                try:
                    check_pod_may_be_recreated(tpu_name, tpu_config, allow_foreign_pod=config.allow_foreign_pod)
                except PodDestructionRefusedError as refusal:
                    logger.error("Refusing to recreate TPU %s: %s", tpu_name, refusal)
                    notifier.notify_error(tpu_name, f"Refusing to recreate: {refusal}", config.command)
                    return 1

                if config.retry_on_preemption:
                    retry_count += 1
                    notifier.notify_preemption(tpu_name, config.command, retry_count)
                    requested_tpu_name = tpu_name
                    config = retry_lap_config(config)
                    logger.info("TPU %s; rerunning the allocation path (attempt %s)", status.state, retry_count)
                    continue

                if status.state == "preempted":
                    # Scope cleanup to the TPU we own. A type-wide cleanup would also
                    # delete sibling jobs' preempted TPUs that those scripts are about to
                    # recover themselves.
                    cleanup_preempted(
                        config.tpu_type,
                        user=config.user,
                        only_name=tpu_name,
                        spot=config.spot,
                        profile=config.tpu_profile,
                    )
                else:
                    cleanup_vanished_queue(tpu_name, tpu_config, spot=config.spot)

                notifier.notify_error(tpu_name, f"TPU {status.state} without --retry-on-preemption", config.command)
                logger.error("TPU %s without --retry-on-preemption", status.state)
                return 1

            notifier.notify_completion(
                tpu_name,
                config.command,
                duration,
                success=False,
                output_tail=status.output_tail,
            )
            logger.error("Job failed with exit code %s", status.exit_code)
            if status.output_tail:
                logger.error("Last output:\n%s", status.output_tail)
            try:
                runner.kill_job()
            except Exception:
                logger.exception("Could not verify teardown on %s after job failure", tpu_name)
            return status.exit_code or 1
        finally:
            runner.cleanup_local_tmux_session()


if __name__ == "__main__":
    config = tyro.cli(TPUJobConfig)
    supervisor_tpu = supervisor_tpu_for(config)
    if supervisor_tpu is not None:
        sys.exit(hand_off_to_supervisor(config, supervisor_tpu))
    sys.exit(run_job(config))
