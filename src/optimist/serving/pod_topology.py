"""Pod topology: which hosts of a TPU pod can form a multi-host serving group, and where each sits in it."""

from collections.abc import Mapping, Sequence
import dataclasses
import itertools
import os
import urllib.request

import jax

Coordinate = tuple[int, int, int]

# Each host owns a 2x2x1 block of chips on the pods this serves, unless the TPU metadata says otherwise.
CHIPS_PER_PROCESS_BOUNDS: Coordinate = (2, 2, 1)
_GROUP_SIZES = (2, 4)


@dataclasses.dataclass(frozen=True)
class WorkerBox:
    """A contiguous block of hosts that can form one JAX process group."""

    # Worker ids in `CLOUD_TPU_TASK_ID` order: task id `i` is `worker_ids[i]`.
    worker_ids: tuple[int, ...]
    # `TPU_PROCESS_BOUNDS`, in hosts.
    process_bounds: Coordinate
    origin: Coordinate


def _parse_coordinate(text: str, *, minimum: int) -> Coordinate:
    parts = text.split(",")
    if len(parts) != 3 or not all(part.strip().isdigit() and int(part) >= minimum for part in parts):
        raise ValueError(f"Expected three integers >= {minimum} as 'x,y,z', got {text!r}.")
    x, y, z = (int(part) for part in parts)
    return x, y, z


def parse_bounds(text: str) -> Coordinate:
    return _parse_coordinate(text, minimum=1)


def worker_coordinates_x_fastest(host_bounds: Coordinate) -> dict[int, Coordinate]:
    """Host grid coordinates by worker id, numbering x fastest, then y, then z."""
    x_hosts, y_hosts, z_hosts = host_bounds
    return {
        x + x_hosts * (y + y_hosts * z): (x, y, z)
        for z, y, x in itertools.product(range(z_hosts), range(y_hosts), range(x_hosts))
    }


def parse_worker_coordinates(text: str) -> dict[int, Coordinate]:
    """Parse `worker=x,y,z` entries separated by ';' (e.g. "0=0,0,0;1=1,0,0")."""
    coordinates = {}
    for entry in text.split(";"):
        worker, separator, bounds = entry.partition("=")
        if not separator or not worker.strip().isdigit():
            raise ValueError(f"Expected 'worker=x,y,z' entries separated by ';', got {entry!r}.")
        if int(worker) in coordinates:
            raise ValueError(f"Worker {int(worker)} is listed more than once in {text!r}; give each worker one entry.")
        coordinates[int(worker)] = _parse_coordinate(bounds, minimum=0)
    return coordinates


def enumerate_worker_boxes(
    host_bounds: Coordinate,
    *,
    coordinates: Mapping[int, Coordinate] | None = None,
    sizes: Sequence[int] = _GROUP_SIZES,
) -> list[WorkerBox]:
    """Every axis-aligned block of 2 or 4 hosts in the host grid, with its `TPU_PROCESS_BOUNDS`.

    A multi-host process group must be a contiguous box, so a shape wider than the grid along an axis (a
    1x1x4 column of a 2x2x2 grid) does not exist. Inside a box, workers are listed x-fastest, which is the
    `CLOUD_TPU_TASK_ID` order that `TPU_PROCESS_ADDRESSES` must follow. `coordinates` overrides the default
    x-fastest worker numbering.
    """
    coordinates = dict(worker_coordinates_x_fastest(host_bounds) if coordinates is None else coordinates)
    worker_at = {coordinate: worker for worker, coordinate in coordinates.items()}
    if len(worker_at) != len(coordinates):
        raise ValueError("Two workers share a host coordinate.")
    grid = set(itertools.product(*(range(bound) for bound in host_bounds)))
    if set(worker_at) != grid:
        raise ValueError(
            f"The worker coordinates must name every host of the {host_bounds} grid exactly once; "
            f"missing {sorted(grid - set(worker_at))}, outside the grid {sorted(set(worker_at) - grid)}."
        )
    boxes = []
    for shape in itertools.product(*(range(1, bound + 1) for bound in host_bounds)):
        if shape[0] * shape[1] * shape[2] not in sizes:
            continue
        origin_ranges = [range(bound - extent + 1) for bound, extent in zip(host_bounds, shape, strict=True)]
        for origin in itertools.product(*origin_ranges):
            members = [
                (x, y, z)
                for z, y, x in itertools.product(
                    *(
                        range(start, start + extent)
                        for start, extent in zip(reversed(origin), reversed(shape), strict=True)
                    )
                )
            ]
            boxes.append(WorkerBox(tuple(worker_at[member] for member in members), shape, origin))
    return boxes


def format_worker_boxes(
    boxes: Sequence[WorkerBox], *, this_worker: int | None, chips_per_process_bounds: Coordinate
) -> list[str]:
    """One line per box, those containing `this_worker` first, each with the environment a member needs."""
    ordered = sorted(boxes, key=lambda box: (this_worker not in box.worker_ids, len(box.worker_ids)))
    lines = []
    for box in ordered:
        workers = ",".join(f"w{worker}" for worker in box.worker_ids)
        task_ids = " ".join(f"w{worker}->{task_id}" for task_id, worker in enumerate(box.worker_ids))
        bounds = ",".join(str(bound) for bound in box.process_bounds)
        chips = ",".join(str(bound) for bound in chips_per_process_bounds)
        lines.append(
            f"box {{{workers}}}: TPU_PROCESS_BOUNDS={bounds} TPU_CHIPS_PER_PROCESS_BOUNDS={chips} "
            f"CLOUD_TPU_TASK_ID: {task_ids}"
        )
    return lines


def parse_tpu_env(text: str) -> dict[str, str]:
    """Parse the TPU VM's `tpu-env` metadata attribute: one `KEY: 'value'` per line."""
    environment = {}
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        if separator:
            environment[key.strip()] = value.strip().strip("'\"")
    return environment


def fetch_tpu_env() -> dict[str, str]:
    request = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/tpu-env",
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            return parse_tpu_env(response.read().decode("utf-8"))
    except OSError as error:
        raise ValueError(
            "Could not read the TPU metadata (is this a TPU VM?); pass --host-bounds x,y,z "
            f"(and --this-worker) instead: {error}"
        ) from error


def verify_host_coordinate(coordinates: Mapping[int, Coordinate], this_worker: int, chips_per_host: Coordinate) -> str:
    """Compare the layout's coordinate for this worker with the one JAX reports for this host's first chip.

    Initializing JAX on a pod worker waits for every other worker of the pod unless the process is confined to
    this host, so this refuses to run unless the environment already does that (`TPU_PROCESS_BOUNDS=1,1,1` and no
    `TPU_PROCESS_ADDRESSES`), rather than hang.
    """
    if os.environ.get("TPU_PROCESS_BOUNDS") != "1,1,1" or "TPU_PROCESS_ADDRESSES" in os.environ:
        raise ValueError(
            "--verify-host-coordinate initializes JAX, which would wait for the rest of the pod unless this process "
            "is confined to the host: export TPU_PROCESS_BOUNDS=1,1,1 (and TPU_CHIPS_PER_PROCESS_BOUNDS, "
            "TPU_VISIBLE_CHIPS for this host's chips) and leave TPU_PROCESS_ADDRESSES unset."
        )
    chip_coordinates = tuple(jax.devices()[0].coords)
    observed = tuple(chip // per_host for chip, per_host in zip(chip_coordinates, chips_per_host, strict=True))
    if observed != coordinates[this_worker]:
        raise ValueError(
            f"Worker {this_worker} is laid out at host coordinate {coordinates[this_worker]} but its first chip "
            f"{chip_coordinates} is in host block {observed}; pass --worker-coordinates."
        )
    return f"verified: w{this_worker} is host {observed}."
