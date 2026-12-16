#!/usr/bin/env python3
"""Check status of all TPUs in the GCP project.

Lists queued resources and TPU VMs across all configured zones, and for each
READY TPU SSHes in to report who is running what job.

The listing uses one zone-wildcard gcloud call per project and resource type,
and the probes use plain ``ssh`` to worker 0's external IP rather than
``gcloud compute tpus tpu-vm ssh``: each gcloud SSH starts the Cloud SDK and
falls back to the internal IP when a TPU has no external one, which from
outside the VPC hangs on TCP timeouts and gcloud's retries.

With the example profile, `ada` selects the SSH identity. The listing includes other users' TPUs.

    python -m scripts.tpu_status --user ada
    python -m scripts.tpu_status --user ada --zones europe-west4-a
    python -m scripts.tpu_status --user ada --zones europe-west4-a europe-west4-b
"""

import concurrent.futures
import dataclasses
import getpass
import subprocess

import tyro

from optimist.tpu.config import TPU_DEPLOYMENTS
from optimist.tpu.config import TPU_PROFILES
from optimist.tpu.config import get_tpu_user
from optimist.tpu.gcloud import direct_ssh_options
from optimist.tpu.gcloud import list_queued_resources
from optimist.tpu.gcloud import list_tpus

_SYSTEM_PROC_PATTERNS = [
    "unattended-upgrades",
    "networkd-dispatcher",
    "ModemManager",
    "accounts-daemon",
    "/usr/bin/python3 /usr/bin/",
]

_PROBE_COMMAND = "ps aux --no-header | grep -E 'python|uv' | grep -v grep"
# `ps aux` prints ten fields (USER through TIME) before the COMMAND field, which may contain spaces.
_PS_AUX_COMMAND_FIELD_INDEX = 10
_SSH_CONNECT_TIMEOUT_SECONDS = 5
# Bounds a worker that accepts the connection but then stalls, e.g. one swapping under load.
_SSH_TOTAL_TIMEOUT_SECONDS = 20
# ssh reserves this exit status for its own failures; any other status is the remote command's.
_SSH_ERROR_EXIT_STATUS = 255


@dataclasses.dataclass
class Args:
    """Check TPU status across GCP zones."""

    user: str
    """Registered TPU user selecting the SSH identity."""

    zones: list[str] | None = None
    """Zones to check. Defaults to every configured deployment zone."""


@dataclasses.dataclass
class _TPURow:
    name: str
    project: str
    zone: str
    accelerator_type: str
    state: str
    worker0_external_ip: str | None = None
    job_owner: str = "-"
    active_job: str = "-"


def _parse_resource_path(full_path: str) -> tuple[str, str]:
    """Split ``projects/<p>/locations/<zone>/<collection>/<name>`` into (zone, name)."""
    parts = full_path.split("/")
    assert len(parts) == 6, full_path
    assert parts[0] == "projects", full_path
    assert parts[2] == "locations", full_path
    return parts[3], parts[5]


def _worker0_external_ip(tpu: dict) -> str | None:
    endpoints = tpu.get("networkEndpoints", [])
    if not endpoints:
        return None
    return endpoints[0].get("accessConfig", {}).get("externalIp")


def _list_rows(project: str, zones: set[str]) -> list[_TPURow]:
    """List the queued resources and TPU VMs of one project in the given zones.

    A queued resource that already has a VM is reported through the VM, whose
    state is the more specific of the two.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        queued_future = executor.submit(list_queued_resources, "-", project)
        tpus_future = executor.submit(list_tpus, "-", project)
        queued = queued_future.result()
        tpus = tpus_future.result()

    vm_rows = []
    for tpu in tpus:
        zone, name = _parse_resource_path(tpu["name"])
        vm_rows.append(
            _TPURow(
                name=name,
                project=project,
                zone=zone,
                accelerator_type=tpu.get("acceleratorType", "?"),
                state=tpu.get("state", "UNKNOWN"),
                worker0_external_ip=_worker0_external_ip(tpu),
            )
        )
    vm_locations = {(row.zone, row.name) for row in vm_rows}

    queued_rows = []
    for queued_resource in queued:
        zone, name = _parse_resource_path(queued_resource["name"])
        if (zone, name) in vm_locations:
            continue
        node_specs = queued_resource.get("tpu", {}).get("nodeSpec", [])
        accelerator_type = node_specs[0].get("node", {}).get("acceleratorType", "?") if node_specs else "?"
        state = queued_resource.get("state", {}).get("state", "UNKNOWN")
        queued_rows.append(
            _TPURow(name=name, project=project, zone=zone, accelerator_type=accelerator_type, state=state)
        )

    rows = [row for row in [*queued_rows, *vm_rows] if row.zone in zones]
    # Stable sort, so queued resources stay ahead of VMs within a zone.
    return sorted(rows, key=lambda row: row.zone)


def _get_process_info(row: _TPURow, *, ssh_user: str, ssh_options: list[str]) -> tuple[str, str]:
    """SSH into worker 0 of a READY TPU and describe its first non-system Python or uv process.

    Returns ``(job_owner, job_description)`` for the first such process in ``ps`` order, ``("-", "IDLE")`` when none
    runs, and ``("?", <reason>)`` when worker 0 has no external IP or SSH fails or times out.
    """
    if row.worker0_external_ip is None:
        return "?", "unreachable: no external IP"

    ssh_argv = [
        "ssh",
        *ssh_options,
        "-o",
        f"ConnectTimeout={_SSH_CONNECT_TIMEOUT_SECONDS}",
        "-o",
        "BatchMode=yes",
        f"{ssh_user}@{row.worker0_external_ip}",
        _PROBE_COMMAND,
    ]
    try:
        result = subprocess.run(
            ssh_argv,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=_SSH_TOTAL_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "?", f"SSH timed out after {_SSH_TOTAL_TIMEOUT_SECONDS}s"
    if result.returncode == _SSH_ERROR_EXIT_STATUS:
        stderr_lines = result.stderr.strip().splitlines()
        return "?", f"SSH failed: {stderr_lines[-1] if stderr_lines else 'exit 255'}"

    lines = [
        line for line in result.stdout.splitlines() if not any(pattern in line for pattern in _SYSTEM_PROC_PATTERNS)
    ]
    if not lines:
        return "-", "IDLE"

    ps_fields = lines[0].split(None, _PS_AUX_COMMAND_FIELD_INDEX)
    job_owner = ps_fields[0]
    command = (
        ps_fields[_PS_AUX_COMMAND_FIELD_INDEX]
        if len(ps_fields) > _PS_AUX_COMMAND_FIELD_INDEX
        else " ".join(ps_fields[1:])
    )

    script_name = None
    for token in command.split():
        if token.endswith(".py"):
            script_name = token.rsplit("/", 1)[-1]
            break

    return job_owner, script_name or command[:60]


def main(args: Args) -> None:
    user_config = get_tpu_user(args.user)
    ssh_user = user_config.ssh_user or getpass.getuser()
    ssh_options = direct_ssh_options()

    deployments = [*TPU_DEPLOYMENTS.values(), *TPU_PROFILES.values()]
    configured_locations = {(deployment.project, deployment.zone) for deployment in deployments}
    if args.zones is not None:
        unknown_zones = set(args.zones) - {zone for _, zone in configured_locations}
        if unknown_zones:
            raise ValueError(f"Unknown TPU zones: {sorted(unknown_zones)}")
        locations = {(project, zone) for project, zone in configured_locations if zone in args.zones}
    else:
        locations = configured_locations

    zones_by_project: dict[str, set[str]] = {}
    for project, zone in locations:
        zones_by_project.setdefault(project, set()).add(zone)

    rows: list[_TPURow] = []
    for project in sorted(zones_by_project):
        rows.extend(_list_rows(project, zones_by_project[project]))

    if not rows:
        print("No TPUs found.")
        return

    # Plain ssh processes are small, so every READY TPU is probed at once.
    ready_rows = [row for row in rows if row.state == "READY"]
    if ready_rows:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready_rows)) as executor:
            futures = {
                executor.submit(_get_process_info, row, ssh_user=ssh_user, ssh_options=ssh_options): row
                for row in ready_rows
            }
            for future, row in futures.items():
                row.job_owner, row.active_job = future.result()

    headers = ["TPU", "Project", "Zone", "Type", "State", "User", "Active Job"]
    table = [
        [row.name, row.project, row.zone, row.accelerator_type, row.state, row.job_owner, row.active_job]
        for row in rows
    ]
    column_widths = [max(len(value) for value in column) for column in zip(headers, *table, strict=True)]

    def format_line(values: list[str]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, column_widths, strict=True))

    print(format_line(headers))
    print("  ".join("-" * width for width in column_widths))
    for values in table:
        print(format_line(values))


if __name__ == "__main__":
    main(tyro.cli(Args))
