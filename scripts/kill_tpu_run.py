#!/usr/bin/env python3
"""Kill a training job currently running on a TPU.

Tears down the tmux session that `run_on_tpu.py` launches, checks for
remaining training or DataLoader processes on every worker, and
removes the local tmux mirror windows that `JobRunner` may have created
on the launching machine. Leaves the TPU itself running so a subsequent
`run_on_tpu.py` launch can reuse it.

Only a managed pod whose name matches the selected user's resource owner and whose
live accelerator matches its name can be stopped. An explicit type is an assertion,
never permission to stop a legacy or foreign pod.

Use the exact working directory from the original launch. The stop command reports failure if
any worker is unreachable or still reports training processes. Inspect those processes separately.

    python -m scripts.kill_tpu_run --user ada --tpu-name v6e-ada-spot-8-0 \
      --working-dir /nfs/shared/ada/optimist-runs/probe-001
    python -m scripts.kill_tpu_run --user ada --tpu-name v5e-ada-spot-64-0 --tpu-profile europe-v5e-spot
"""

import dataclasses
import logging
import sys

import tyro

from optimist.tpu.config import TPUConfigWithType
from optimist.tpu.config import get_tpu_config
from optimist.tpu.config import get_tpu_name_prefix
from optimist.tpu.config import get_worker_count
from optimist.tpu.config import parse_pod_name
from optimist.tpu.gcloud import describe_tpu
from optimist.tpu.job import JobRunner
from optimist.tpu.job import kill_local_tmux_sessions_for_tpu

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class KillTPURunConfig:
    user: str
    """Registered TPU user selecting resource, storage, and SSH identity."""

    tpu_name: str
    """Managed TPU VM name (e.g., 'v6e-ada-spot-8-0' or 'v5e-ada-64-2')."""

    tpu_type: str | None = None
    """Expected TPU type (e.g., 'v6e-8'). Inferred from --tpu-name when omitted."""

    tpu_profile: str | None = None
    """Deployment profile selecting the TPU's zone and project."""

    working_dir: str | None = None
    """Working directory identifying the launcher wrapper. Defaults to the selected user's checkout."""

    session_name: str = "job"
    """Remote tmux session name to kill."""

    skip_local_tmux: bool = False
    """If true, leave local tmux mirror windows alone."""

    verbose: bool = False
    """Show all gcloud commands being executed."""


def _verified_target(config: KillTPURunConfig) -> TPUConfigWithType:
    pod = parse_pod_name(config.tpu_name)
    if pod is None or pod.size <= 0:
        raise ValueError(f"Cannot establish owner and shape from {config.tpu_name!r}.")
    tpu_type = f"{pod.family}-{pod.size}"
    if config.tpu_type is not None and config.tpu_type != tpu_type:
        raise ValueError(f"Expected {config.tpu_type}, but {config.tpu_name!r} names a {tpu_type}.")
    target = get_tpu_config(tpu_type, user=config.user, profile=config.tpu_profile)
    prefix = get_tpu_name_prefix(tpu_type, resource_owner=target.resource_owner, is_spot=pod.is_spot)
    expected_name = prefix if pod.index is None else f"{prefix}-{pod.index}"
    if config.tpu_name != expected_name:
        raise ValueError(f"Refusing to stop {config.tpu_name!r}. Expected {expected_name!r} for {config.user!r}.")

    node = describe_tpu(config.tpu_name, target.zone, target.project)
    if not node or node.get("name", "").rsplit("/", 1)[-1] != config.tpu_name or node.get("state") != "READY":
        raise ValueError(f"Could not confirm that {config.tpu_name!r} is ready in {target.zone}.")
    accelerator = node.get("acceleratorType", "").rsplit("/", 1)[-1]
    endpoints = node.get("networkEndpoints") or []
    if accelerator not in (target.accelerator_type, tpu_type) or len(endpoints) != get_worker_count(tpu_type):
        raise ValueError(f"Live accelerator or worker count for {config.tpu_name!r} does not match {tpu_type}.")
    return target


def kill_run(config: KillTPURunConfig) -> int:
    """Kill the job running on a TPU. Returns shell exit code."""
    try:
        tpu_config = _verified_target(config)
    except (ValueError, OSError) as error:
        logger.error("Refusing to stop the job: %s", error)
        return 1
    tpu_type = tpu_config.tpu_type
    num_workers = get_worker_count(tpu_type)
    working_dir = config.working_dir or tpu_config.default_working_dir

    logger.info(
        "Killing run on TPU %s (type=%s, zone=%s, %d workers)",
        config.tpu_name,
        tpu_type,
        tpu_config.zone,
        num_workers,
    )

    runner = JobRunner(
        config.tpu_name,
        tpu_config.zone,
        tpu_config.project,
        working_dir,
        notifier=None,
        num_workers=num_workers,
        ssh_user=tpu_config.ssh_user,
    )
    try:
        runner.kill_job(session_name=config.session_name)
    except Exception as e:
        logger.error("Failed to kill remote job: %s", e)
        return 1

    if not config.skip_local_tmux:
        killed = kill_local_tmux_sessions_for_tpu(config.tpu_name)
        if killed:
            logger.info("Killed %d local tmux mirror session(s) for TPU %s", killed, config.tpu_name)

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    config = tyro.cli(KillTPURunConfig)
    if config.verbose:
        logging.getLogger("optimist.tpu.gcloud").setLevel(logging.DEBUG)
    sys.exit(kill_run(config))
