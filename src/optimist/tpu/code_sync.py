"""Code synchronization utilities for TPU."""

from collections.abc import Sequence
import concurrent.futures
import logging
from pathlib import Path
import shlex
import subprocess

from optimist.tpu.gcloud import ssh_command

logger = logging.getLogger(__name__)

# Paths never carried to the TPU. `.gitignore` handles the rest via rsync's `--filter=:- .gitignore`.
# The gitignored lab file synced anyway, relative to the checkout root.
LOCAL_PROFILES_PATH = "src/optimist/tpu/local_profiles.py"

_SYNC_EXCLUDES = (
    ".git",
    ".netrc",
    ".venv",
    "__pycache__",
    "*.pyc",
    "wandb",
    ".DS_Store",  # macOS metadata
    "._*",  # macOS resource forks
    ".claude/worktrees",  # worktrees have permission issues on NFS
)


def _resolve_rsync_transport(
    tpu_name: str,
    zone: str,
    project: str,
    *,
    worker: int,
    ssh_user: str | None,
) -> tuple[str, str]:
    """Resolve gcloud's TPU connection into an rsync-compatible SSH transport."""
    ssh_target = f"{ssh_user}@{tpu_name}" if ssh_user else tpu_name
    result = subprocess.run(
        [
            "gcloud",
            "compute",
            "tpus",
            "tpu-vm",
            "ssh",
            ssh_target,
            f"--zone={zone}",
            f"--project={project}",
            f"--worker={worker}",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in reversed(result.stdout.splitlines()):
        ssh_args = shlex.split(line)
        if ssh_args and Path(ssh_args[0]).name == "ssh":
            remote_target = ssh_args.pop()
            ssh_args = [arg for arg in ssh_args if arg != "-t"]
            return shlex.join(ssh_args), remote_target
    raise RuntimeError(f"gcloud did not return an SSH command for TPU {tpu_name} worker {worker}")


def _sync_code_to_worker(
    local_dir: str | Path,
    tpu_name: str,
    zone: str,
    remote_dir: str,
    project: str,
    *,
    worker: int,
    dry_run: bool = False,
    ssh_user: str | None = None,
) -> None:
    local_dir = Path(local_dir)

    # Existing trees must already be writable by this account. Never change shared permissions.
    if not dry_run:
        ssh_command(
            tpu_name,
            zone,
            f"mkdir -p -- {shlex.quote(remote_dir)}",
            project=project,
            worker=str(worker),
            ssh_user=ssh_user,
        )

    ssh_cmd, remote_target = _resolve_rsync_transport(
        tpu_name,
        zone,
        project,
        worker=worker,
        ssh_user=ssh_user,
    )

    rsync_args = [
        "rsync",
        "-rltvz",
        "--progress",
        "--omit-dir-times",  # remote filesystems may reject directory timestamp updates
        # The lab's TPU users and deployments are gitignored but every launch on the pod reads them. An include
        # before the .gitignore filter wins, since rsync applies the first rule that matches.
        f"--include=/{LOCAL_PROFILES_PATH}",
        "--filter=:- .gitignore",  # respect .gitignore files
        *[f"--exclude={pattern}" for pattern in _SYNC_EXCLUDES],
        "-e",
        ssh_cmd,
        f"{local_dir}/",  # trailing slash = contents
        f"{remote_target}:{remote_dir}",
    ]

    if dry_run:
        rsync_args.insert(1, "-n")

    logger.info("Syncing code from %s to %s worker %d:%s", local_dir, tpu_name, worker, remote_dir)
    subprocess.run(rsync_args, check=True)


def sync_code(
    local_dir: str | Path,
    tpu_name: str,
    zone: str,
    remote_dir: str,
    project: str,
    *,
    workers: Sequence[int] = (0,),
    dry_run: bool = False,
    ssh_user: str | None = None,
) -> None:
    """Sync code to each requested worker. A dry run previews transfers without creating directories."""
    if not workers:
        raise ValueError("workers must contain at least one TPU worker index")
    if len(set(workers)) != len(workers) or any(worker < 0 for worker in workers):
        raise ValueError(f"workers must be unique nonnegative indices, got {workers!r}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(workers), 4)) as executor:
        futures = [
            executor.submit(
                _sync_code_to_worker,
                local_dir,
                tpu_name,
                zone,
                remote_dir,
                project,
                worker=worker,
                dry_run=dry_run,
                ssh_user=ssh_user,
            )
            for worker in workers
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    logger.info("Code sync complete on %d worker(s)", len(workers))


def install_deps(
    tpu_name: str,
    zone: str,
    remote_dir: str,
    project: str,
    *,
    ssh_user: str | None = None,
    shared_filesystem: bool = True,
) -> None:
    """Synchronize TPU dependencies and verify that ``JointLtxDiT`` imports.

    Shared-filesystem deployments install once on worker 0. Local-disk
    deployments install independently on every worker.

    Args:
        tpu_name: TPU VM name
        zone: GCP zone
        remote_dir: Remote project directory containing pyproject.toml
        project: GCP project ID
        ssh_user: Remote Linux user. ``None`` uses gcloud's default user.
        shared_filesystem: Whether every worker sees worker 0's environment.

    Raises:
        subprocess.CalledProcessError: if the ``uv sync`` fails (via
            ``ssh_command``'s default ``check=True``).
    """
    # A shared venv still resolves its interpreter through each worker's local uv installation.
    # Install it everywhere before creating the venv so workers never race to replace the shared directory.
    ssh_command(
        tpu_name,
        zone,
        "~/.local/bin/uv python install 3.12",
        project=project,
        worker="all",
        ssh_user=ssh_user,
    )
    logger.info("Installing dependencies on TPU %s", tpu_name)
    ssh_command(
        tpu_name,
        zone,
        (
            f"cd {remote_dir} && "
            # Installing with one thread per TPU VM CPU overwhelms shared NFS with metadata operations.
            "UV_CONCURRENT_INSTALLS=8 ~/.local/bin/uv sync "
            "--extra tpu --extra maxdiffusion --extra rlds && "
            "~/.local/bin/uv run --no-sync python -c "
            "'from maxdiffusion.models.ltx2.transformer_ltx2_joint import JointLtxDiT'"
        ),
        project=project,
        worker="0" if shared_filesystem else "all",
        ssh_user=ssh_user,
    )
    logger.info("Dependency installation complete")
