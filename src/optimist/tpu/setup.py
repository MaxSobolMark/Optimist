"""TPU setup operations for NFS mounts and host tooling."""

import concurrent.futures
import dataclasses
import logging
import subprocess

from optimist.tpu.config import TPUConfigWithType
from optimist.tpu.gcloud import ssh_command

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class SetupVerificationResult:
    """Outcome of bounded setup verification.

    ``unreachable_workers`` distinguishes connectivity failures from incomplete
    setup on reachable workers. ``error_message`` describes a failed result.
    """

    success: bool
    unreachable_workers: list[int]
    error_message: str | None = None


def setup_tpu(tpu_name: str, config: TPUConfigWithType) -> None:
    """Mount NFS (when the deployment uses it) and install the host tooling required by TPU jobs.

    This setup does not mount GCS; callers must access GCS objects through ``gs://`` URIs.

    Args:
        tpu_name: TPU VM name
        config: TPU configuration
    """
    logger.info("Setting up TPU %s", tpu_name)
    install_host_packages(tpu_name, config)
    if config.uses_nfs:
        mount_nfs(tpu_name, config)
    install_uv(tpu_name, config)
    fix_tpu_logs_permissions(tpu_name, config)
    logger.info("TPU %s setup complete", tpu_name)


def kill_unattended_upgrades(tpu_name: str, config: TPUConfigWithType) -> None:
    """Kill unattended-upgrades process that holds apt lock on fresh VMs.

    Args:
        tpu_name: TPU VM name
        config: Resolved deployment and user configuration.
    """
    logger.info("Killing unattended-upgrades on TPU %s (if running)", tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        "sudo systemctl stop unattended-upgrades.service apt-daily.service apt-daily-upgrade.service 2>/dev/null || true; "
        "sudo systemctl mask unattended-upgrades.service apt-daily.service apt-daily-upgrade.service 2>/dev/null || true; "
        "sudo killall -9 unattended-upgrade apt-get apt 2>/dev/null || true; "
        "sudo rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock; "
        "sudo dpkg --configure -a 2>&1 | tail -3",
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )


def install_host_packages(tpu_name: str, config: TPUConfigWithType) -> None:
    """Install packages required by the selected TPU deployment."""
    kill_unattended_upgrades(tpu_name, config)
    packages = ("ffmpeg", "nfs-common") if config.uses_nfs else ("ffmpeg",)
    package_names = " ".join(packages)
    ssh_command(
        tpu_name,
        config.zone,
        f"missing=$(for pkg in {package_names}; do "
        'dpkg -s "$pkg" >/dev/null 2>&1 || echo "$pkg"; '
        "done); "
        'if [ -n "$missing" ]; then '
        "sudo apt -o DPkg::Lock::Timeout=300 -y update && "
        "sudo apt -o DPkg::Lock::Timeout=300 -y install $missing; "
        "fi; "
        f"for pkg in {package_names}; do "
        'dpkg -s "$pkg" >/dev/null 2>&1 || exit 1; '
        "done",
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )


def mount_nfs(tpu_name: str, config: TPUConfigWithType) -> None:
    """Mount NFS on all workers of a TPU.

    Args:
        tpu_name: TPU VM name
        config: TPU configuration
    """
    nfs_server = config.nfs_server
    mount_path = config.nfs_mount_path
    if nfs_server is None or mount_path is None:
        raise ValueError("mount_nfs requires a deployment with configured NFS storage")

    logger.info("Creating mount directory %s on TPU %s", mount_path, tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        f"sudo mkdir -p -m 777 {mount_path}",
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )

    logger.info("Mounting NFS %s to %s on TPU %s", nfs_server, mount_path, tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        f"mountpoint -q {mount_path} || sudo mount -o rw,intr {nfs_server} {mount_path}",
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )


def install_uv(tpu_name: str, config: TPUConfigWithType) -> None:
    """Install uv on all workers of a TPU.

    Args:
        tpu_name: TPU VM name
        config: Resolved deployment and user configuration.
    """
    logger.info("Installing uv on TPU %s", tpu_name)
    # Downstream commands invoke this exact path rather than resolving uv from PATH.
    # Avoiding redundant downloads also prevents all workers from hitting astral.sh together.
    ssh_command(
        tpu_name,
        config.zone,
        'if [ -x "$HOME/.local/bin/uv" ]; then '
        'echo "uv already present"; else curl -LsSf https://astral.sh/uv/install.sh | sh; fi',
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )


def fix_tpu_logs_permissions(tpu_name: str, config: TPUConfigWithType) -> None:
    """Fix /tmp/tpu_logs permissions on all workers.

    TPU logs directory is often created by root or another user, causing permission errors.

    Args:
        tpu_name: TPU VM name
        config: Resolved deployment and user configuration.
    """
    logger.info("Fixing TPU logs permissions on %s", tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        "sudo mkdir -p /tmp/tpu_logs && sudo chmod 777 /tmp/tpu_logs",
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )


def keep_shared_memory_across_logouts(tpu_name: str, config: TPUConfigWithType) -> None:
    """Enable systemd lingering for the SSH user on all workers.

    Without it, logind removes the user's files in /dev/shm when their last session closes (RemoveIPC).
    Jobs stage rolling-fragment caches there and run in tmux, so a dropped monitoring connection, or any
    one-off ssh that logs out, would wipe a running job's cache.
    """
    ssh_command(
        tpu_name,
        config.zone,
        'sudo loginctl enable-linger "$(whoami)"',
        project=config.project,
        worker="all",
        ssh_user=config.ssh_user,
    )


def check_worker_connectivity(
    tpu_name: str,
    zone: str,
    project: str,
    num_workers: int,
    *,
    ssh_user: str | None,
    timeout_per_worker: float = 30,
) -> list[int]:
    """Check which workers are unreachable.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        project: GCP project ID
        num_workers: Total number of workers
        ssh_user: Remote Linux user, or ``None`` to use gcloud's identity.
        timeout_per_worker: Timeout for each worker check in seconds

    Returns:
        List of unreachable worker indices
    """
    unreachable: list[int] = []

    def check_worker(worker_id: int) -> tuple[int, bool]:
        try:
            result = ssh_command(
                tpu_name,
                zone,
                "echo ok",
                project=project,
                worker=str(worker_id),
                check=False,
                timeout=timeout_per_worker,
                ssh_user=ssh_user,
            )
            return worker_id, result.returncode == 0
        except subprocess.TimeoutExpired:
            return worker_id, False
        except Exception:
            return worker_id, False

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_workers, 32)) as executor:
        futures = [executor.submit(check_worker, i) for i in range(num_workers)]
        for future in concurrent.futures.as_completed(futures):
            worker_id, reachable = future.result()
            if not reachable:
                unreachable.append(worker_id)

    return sorted(unreachable)


def verify_setup(
    tpu_name: str,
    config: TPUConfigWithType,
    timeout: float | None = None,
    num_workers: int | None = None,
) -> bool | SetupVerificationResult:
    """Verify that TPU setup is complete.

    Checks every worker for the NFS mount (when configured) and the uv
    executable used by dependency setup.

    Args:
        tpu_name: TPU VM name
        config: TPU configuration
        timeout: Timeout in seconds for the verification command (None for no timeout)
        num_workers: Number of workers, required to diagnose connectivity after a timeout.

    Returns:
        If timeout is None: True if setup is verified, False otherwise
        If timeout is set: SetupVerificationResult with details about unreachable workers
    """
    zone = config.zone
    project = config.project
    checks = ["~/.local/bin/uv --version"]
    if config.uses_nfs:
        assert config.nfs_mount_path is not None
        checks.insert(0, f"mountpoint -q {config.nfs_mount_path}")
    verification_command = " && ".join(checks)

    try:
        result = ssh_command(
            tpu_name,
            zone,
            verification_command,
            project=project,
            worker="all",
            check=False,
            timeout=timeout,
            ssh_user=config.ssh_user,
        )
        if result.returncode == 0:
            if config.uses_nfs:
                logger.info("TPU %s setup verified: NFS mount and uv available", tpu_name)
            else:
                logger.info("TPU %s setup verified: uv available", tpu_name)
            if timeout is not None:
                return SetupVerificationResult(success=True, unreachable_workers=[])
            return True
        logger.info("TPU %s setup incomplete", tpu_name)
        if timeout is not None:
            return SetupVerificationResult(success=False, unreachable_workers=[], error_message="Setup incomplete")
        return False
    except subprocess.TimeoutExpired:
        logger.warning("Timeout verifying TPU %s setup, checking worker connectivity...", tpu_name)
        if num_workers is None:
            raise ValueError("num_workers must be provided when setup verification times out") from None
        unreachable = check_worker_connectivity(
            tpu_name,
            zone,
            project,
            num_workers,
            ssh_user=config.ssh_user,
        )
        if unreachable:
            logger.warning("Unreachable workers on TPU %s: %s", tpu_name, unreachable)
            return SetupVerificationResult(
                success=False,
                unreachable_workers=unreachable,
                error_message=f"Workers {unreachable} are unreachable",
            )
        return SetupVerificationResult(
            success=False,
            unreachable_workers=[],
            error_message="Timeout but all workers reachable - setup may be incomplete",
        )
    except Exception as error:
        logger.warning("Failed to verify TPU %s setup: %s", tpu_name, error)
        if timeout is not None:
            return SetupVerificationResult(success=False, unreachable_workers=[], error_message=str(error))
        return False
