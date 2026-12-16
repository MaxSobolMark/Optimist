"""JAX mesh construction and parameter/activation sharding policies."""

from collections.abc import Callable, Iterator
import contextlib
import logging
import os
import re
from typing import Any

import jax
from jax.experimental import mesh_utils
import jax.numpy as jnp
import numpy as np

from optimist_core import array_typing as at

BATCH_AXIS = "batch"
FSDP_AXIS = "fsdp"
TENSOR_AXIS = "tensor"
DATA_AXIS = (BATCH_AXIS, FSDP_AXIS)


class _MeshState:
    active_mesh: jax.sharding.Mesh | None = None


def make_mesh(num_fsdp_devices: int, num_tensor_devices: int = 1) -> jax.sharding.Mesh:
    """Create a `(batch, fsdp, tensor)` mesh over all available JAX devices.

    The batch-axis size is the device count divided by the requested FSDP and
    tensor axis sizes, which therefore must have a product that divides the
    device count.
    """
    if num_fsdp_devices <= 0 or num_tensor_devices <= 0:
        raise ValueError("FSDP and tensor mesh sizes must be positive.")
    num_model_partition_devices = num_fsdp_devices * num_tensor_devices
    if jax.device_count() % num_model_partition_devices != 0:
        raise ValueError(
            f"Number of devices {jax.device_count()} must be divisible by fsdp_devices ({num_fsdp_devices}) "
            f"times tensor_devices ({num_tensor_devices})."
        )
    num_data_parallel_devices = jax.device_count() // num_model_partition_devices
    mesh_shape = (num_data_parallel_devices, num_fsdp_devices, num_tensor_devices)
    axis_names = (BATCH_AXIS, FSDP_AXIS, TENSOR_AXIS)
    axis_types = (jax.sharding.AxisType.Auto,) * len(axis_names)
    if jax.devices()[0].platform == "tpu":
        return jax.make_mesh(mesh_shape, axis_names, axis_types=axis_types)
    # `jax.make_mesh` rejects any device list spanning more than one slice, and every host is its
    # own slice on GPU, so a multi-node run cannot use it. The mesh it would have built is still
    # correct: `create_device_mesh` — the function `jax.make_mesh` itself calls — orders GPUs by
    # global device id, which keeps each host's devices contiguous along the fastest-varying axis.
    device_mesh = mesh_utils.create_device_mesh(mesh_shape, jax.devices())
    return jax.sharding.Mesh(device_mesh, axis_names, axis_types=axis_types)


def initialize_mesh(
    *,
    tpu_run: bool,
    slurm_run: bool = False,
    checkpoint_base_dir: str,
    num_fsdp_devices: int,
    num_tensor_devices: int = 1,
) -> jax.sharding.Mesh:
    """Initialize distributed JAX when needed and create a `(batch, fsdp, tensor)` mesh.

    TPU runs require a GCS checkpoint root because every process must be able to
    access the same checkpoint directory; SLURM runs reach the same directory
    through the cluster filesystem. Distributed initialization is process global
    and must run once, before the JAX backend is otherwise initialized.
    """
    if tpu_run and not checkpoint_base_dir.startswith("gs://"):
        raise ValueError(f"TPU runs require GCS checkpoint_base_dir (gs://...), got: {checkpoint_base_dir}")
    if tpu_run or slurm_run:
        logging.info("Initializing JAX distributed runtime.")
        # Processes spread over several SLURM jobs (one held allocation per node) each see a one-node job, so
        # SLURM auto-detection would report a single process. Such launches name the process group with
        # `JAX_NUM_PROCESSES` and `JAX_PROCESS_ID`, which JAX does not read itself. JAX does read
        # `JAX_COORDINATOR_ADDRESS` and `JAX_LOCAL_DEVICE_IDS`, and skips cluster auto-detection once all four
        # values are set.
        num_processes = os.environ.get("JAX_NUM_PROCESSES")
        process_id = os.environ.get("JAX_PROCESS_ID")
        if (num_processes is None) != (process_id is None):
            raise ValueError("Set both JAX_NUM_PROCESSES and JAX_PROCESS_ID, or neither.")
        # Large pods can take several minutes to import a shared NFS environment
        # before every process reaches registration or its next collective.
        jax.distributed.initialize(
            num_processes=None if num_processes is None else int(num_processes),
            process_id=None if process_id is None else int(process_id),
            initialization_timeout=1200,
            heartbeat_timeout_seconds=1800,
        )
        # Under SLURM, JAX defaults to one device per process whenever `SLURM_LOCALID` is set, so a
        # one-task-per-node launch silently claims a single GPU unless `JAX_LOCAL_DEVICE_IDS` names
        # the rest. Log what was actually acquired so that misconfiguration is visible here.
        logging.info(
            "JAX distributed runtime: process %d of %d, %d local device(s), %d global.",
            jax.process_index(),
            jax.process_count(),
            jax.local_device_count(),
            jax.device_count(),
        )

    return make_mesh(num_fsdp_devices, num_tensor_devices)


@contextlib.contextmanager
def set_mesh(mesh: jax.sharding.Mesh) -> Iterator[None]:
    """Expose `mesh` to activation constraints and install it as JAX's active mesh.

    Nested invocations are not supported.
    """
    if _MeshState.active_mesh is not None:
        raise ValueError("Cannot nest set_mesh context managers.")
    _MeshState.active_mesh = mesh
    try:
        with jax.sharding.set_mesh(mesh):
            yield
    finally:
        _MeshState.active_mesh = None


def data_parallel_width(mesh: jax.sharding.Mesh) -> int:
    """Number of shards a leading data axis is split into on `mesh`: the product of the `DATA_AXIS` sizes.

    Activations shard over `batch` and `fsdp` jointly, so a row count must divide this, not just the
    `batch` size, to spread evenly (they differ on an fsdp-sharded serving mesh).
    """
    return int(np.prod([mesh.shape[axis] for axis in DATA_AXIS]))


def rows_padded_to_multiple(num_rows: int, multiple: int) -> int:
    """The smallest multiple of `multiple` (a shard count) that is at least `num_rows`, so the rows divide evenly."""
    return -(-num_rows // multiple) * multiple


def repeat_rows_to_count[T](rows: at.PyTree[T], num_rows: int) -> at.PyTree[T]:
    """Cyclically repeat the leading axis of every leaf of `rows` to exactly `num_rows` rows."""

    def tile(leaf: Any) -> jax.Array:
        leaf = jnp.asarray(leaf)
        repeats = -(-num_rows // leaf.shape[0])
        return jnp.concatenate([leaf] * repeats, axis=0)[:num_rows]

    return jax.tree.map(tile, rows)


def activation_sharding_constraint[T](pytree: at.PyTree[T]) -> at.PyTree[T]:
    """Constrain the leading activation axis over `DATA_AXIS` while a mesh is active."""
    if _MeshState.active_mesh is None:
        return pytree
    return jax.lax.with_sharding_constraint(
        pytree, jax.sharding.NamedSharding(_MeshState.active_mesh, jax.sharding.PartitionSpec(DATA_AXIS))
    )


def micro_batch_sharding_constraint[T](pytree: at.PyTree[T]) -> at.PyTree[T]:
    """Constrain the per-micro-batch row axis (axis 1 of `[K, B/K, ...]`) over `DATA_AXIS` while a mesh is active.

    Pinning the layout keeps the micro-batch split a device-local reshape rather than letting the
    partitioner pick a relayout of the raw batch.
    """
    if _MeshState.active_mesh is None:
        return pytree
    return jax.lax.with_sharding_constraint(
        pytree, jax.sharding.NamedSharding(_MeshState.active_mesh, jax.sharding.PartitionSpec(None, DATA_AXIS))
    )


def num_active_data_shards() -> int | None:
    """The number of devices the active mesh splits a batch over (its `DATA_AXIS` size), or None without a mesh."""
    if _MeshState.active_mesh is None:
        return None
    return data_parallel_width(_MeshState.active_mesh)


def map_over_data_shards[T](fn: Callable[[at.PyTree, at.PyTree], T], replicated: at.PyTree, batch: at.PyTree) -> T:
    """`fn(replicated, batch)` computed per device on its `DATA_AXIS` slice of `batch`, while a mesh is active.

    `replicated` (e.g. a frozen module's state) is gathered onto every device for the call only. Left to XLA, a deep
    convolution stack over FSDP-sharded weights can instead gather the activations across the FSDP axis and repeat
    every sample's compute on every device of that axis. `fn` must treat samples independently and return arrays
    whose leading axis is the batch; the per-device outputs are concatenated along it. Without an active mesh, or
    with a batch that does not divide over the data axes, `fn` runs on the whole batch.
    """
    mesh = _MeshState.active_mesh
    if mesh is None:
        return fn(replicated, batch)
    num_data_shards = data_parallel_width(mesh)
    if any(leaf.shape[0] % num_data_shards for leaf in jax.tree.leaves(batch)):
        return fn(replicated, batch)
    data_spec = jax.sharding.PartitionSpec(DATA_AXIS)
    return jax.shard_map(
        fn, mesh=mesh, in_specs=(jax.sharding.PartitionSpec(), data_spec), out_specs=data_spec, check_vma=False
    )(replicated, batch)


def fsdp_sharding(
    pytree: at.PyTree[object],
    mesh: jax.sharding.Mesh,
    *,
    min_size_mbytes: int = 4,
    log: bool = False,
    replicate_path_regex: str | None = None,
    prefer_leading_axis: bool = False,
) -> at.PyTree[jax.sharding.NamedSharding]:
    """Choose FSDP and LTX-specific tensor sharding for every array in a pytree.

    Args:
        pytree: Arrays or array-like shape descriptors to assign shardings to.
        mesh: Mesh providing `fsdp` and `tensor` partition axes.
        min_size_mbytes: Replicate arrays smaller than this threshold in MiB.
        log: Log sharding decisions for eligible arrays.
        replicate_path_regex: Replicate arrays whose tree paths match this regular expression.
        prefer_leading_axis: Among equally large axes divisible by the FSDP size, shard the leading one instead
            of the trailing one.

    Returns:
        A matching pytree of `NamedSharding` objects. Expert and LTX FFN and attention
        kernels use path-specific tensor-parallel rules; other eligible arrays
        are sharded on their largest dimension divisible by the FSDP axis.
    """
    min_size_bytes = min_size_mbytes * 2**20
    replicate_pattern = re.compile(replicate_path_regex) if replicate_path_regex is not None else None

    def _shard_array(key_path, array: object) -> jax.sharding.NamedSharding:
        if mesh.shape[FSDP_AXIS] == 1 and mesh.shape[TENSOR_AXIS] == 1:
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        if not hasattr(array, "shape"):
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        if len(array.shape) < 2:
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        if (array_size_bytes := np.prod(array.shape) * np.dtype(array.dtype).itemsize) < min_size_bytes:
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        key_path_string = jax.tree_util.keystr(key_path)
        if replicate_pattern is not None and replicate_pattern.search(key_path_string):
            if log:
                logging.info(
                    f"Replicating {key_path_string} of shape {array.shape} ({array_size_bytes / 2**20:.2f} MiB): "
                    "matched replicate_path_regex"
                )
            return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

        tensor_size = mesh.shape[TENSOR_AXIS]

        # FFN projections partition the intermediate dimension on the tensor axis and the model dimension on
        # FSDP: the MoT experts' `ffn` (`act_fn.proj` in, `proj_out` out) and LTX's `ff` (`net_0` in, `net_2` out).
        # NNX paths use bracket notation, not dotted names.
        in_expert_ffn = "ffn" in key_path_string
        in_ltx_ffn = "['ff']" in key_path_string
        is_expert_ffn_projection = in_expert_ffn and (
            "proj_out" in key_path_string or ("act_fn" in key_path_string and "proj" in key_path_string)
        )
        is_ltx_ffn_projection = in_ltx_ffn and ("['net_0']" in key_path_string or "['net_2']" in key_path_string)
        is_ffn_kernel = "kernel" in key_path_string and (is_expert_ffn_projection or is_ltx_ffn_projection)
        if tensor_size > 1 and is_ffn_kernel:
            intermediate_axis = int(np.argmax(array.shape))
            candidate_axis_sizes = [
                axis_size if axis_index != intermediate_axis else -1 for axis_index, axis_size in enumerate(array.shape)
            ]
            model_axis = int(np.argmax(candidate_axis_sizes))
            if (
                array.shape[intermediate_axis] % tensor_size == 0
                and array.shape[model_axis] % mesh.shape[FSDP_AXIS] == 0
            ):
                partition_axes: list[str | None] = [None] * len(array.shape)
                partition_axes[intermediate_axis] = TENSOR_AXIS
                partition_axes[model_axis] = FSDP_AXIS
                if log:
                    logging.info(
                        f"Tensor-parallel sharding {key_path_string} of shape {array.shape}: intermediate axis "
                        f"{intermediate_axis} on {TENSOR_AXIS}, model axis {model_axis} on {FSDP_AXIS}"
                    )
                return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*partition_axes))
            raise ValueError(
                f"Cannot tensor-shard required FFN kernel {key_path_string} with shape {array.shape} "
                f"on mesh {mesh.shape}: axis {intermediate_axis} must be divisible by tensor size {tensor_size}, "
                f"and axis {model_axis} must be divisible by FSDP size {mesh.shape[FSDP_AXIS]}."
            )
        if tensor_size > 1 and (in_expert_ffn or in_ltx_ffn) and "kernel" in key_path_string:
            raise ValueError(f"No tensor-sharding rule matches FFN kernel {key_path_string} with shape {array.shape}.")

        # Q/K/V projections are column-parallel on their final axis; the output projection
        # is row-parallel on its penultimate axis. Selecting axes relative to the end
        # accommodates a leading scan/stack axis. The model's logical-axis rules also map
        # activation heads to the tensor mesh axis.
        # Match projection names in bracket notation (e.g. "['value']") so they cannot
        # false-match the "['kernel'].value" nnx leaf suffix that ends every param path
        # (a bare "value" substring would classify proj_attn as a Q/K/V projection).
        is_attention_kernel = "attn" in key_path_string and "kernel" in key_path_string
        # LTX's column-parallel projections are `to_q`/`to_k`/`to_v` and the per-head `to_gate_logits`; its
        # row-parallel output projection is `to_out`.
        is_attention_column_parallel_kernel = is_attention_kernel and any(
            f"['{projection_name}']" in key_path_string
            for projection_name in (
                "query",
                "key",
                "value",
                "add_k_proj",
                "add_v_proj",
                "to_q",
                "to_k",
                "to_v",
                "to_gate_logits",
            )
        )
        is_attention_row_parallel_kernel = is_attention_kernel and any(
            f"['{projection_name}']" in key_path_string for projection_name in ("proj_attn", "to_out")
        )
        if tensor_size > 1 and (is_attention_column_parallel_kernel or is_attention_row_parallel_kernel):
            head_axis = len(array.shape) - 1 if is_attention_column_parallel_kernel else len(array.shape) - 2
            model_axis = len(array.shape) - 2 if is_attention_column_parallel_kernel else len(array.shape) - 1
            if array.shape[head_axis] % tensor_size == 0 and array.shape[model_axis] % mesh.shape[FSDP_AXIS] == 0:
                partition_axes: list[str | None] = [None] * len(array.shape)
                partition_axes[head_axis] = TENSOR_AXIS
                partition_axes[model_axis] = FSDP_AXIS
                if log:
                    logging.info(
                        f"Tensor-parallel attention sharding {key_path_string} of shape {array.shape}: head axis "
                        f"{head_axis} on {TENSOR_AXIS}, model axis {model_axis} on {FSDP_AXIS}"
                    )
                return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*partition_axes))
            raise ValueError(
                f"Cannot tensor-shard required attention kernel {key_path_string} with shape {array.shape} "
                f"on mesh {mesh.shape}: axis {head_axis} must be divisible by tensor size {tensor_size}, "
                f"and axis {model_axis} must be divisible by FSDP size {mesh.shape[FSDP_AXIS]}."
            )
        if tensor_size > 1 and is_attention_kernel:
            raise ValueError(
                f"No tensor-sharding rule matches attention kernel {key_path_string} with shape {array.shape}."
            )

        if prefer_leading_axis:
            axes_by_size = sorted(range(len(array.shape)), key=lambda axis: (-array.shape[axis], axis))
        else:
            axes_by_size = np.argsort(array.shape)[::-1]
        partition_axes = [None] * len(axes_by_size)
        for axis_index in axes_by_size:
            if array.shape[axis_index] % mesh.shape[FSDP_AXIS] == 0:
                if log:
                    logging.info(
                        f"Sharding {key_path_string} of shape {array.shape} "
                        f"({array_size_bytes / 2**20:.2f} MiB) along axis {axis_index}"
                    )
                partition_axes[axis_index] = FSDP_AXIS
                return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*partition_axes))

        if log:
            logging.warning(
                f"Could not find a valid sharding for {key_path_string} of shape {array.shape} "
                f"with mesh of shape {mesh.shape}"
            )
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    return jax.tree_util.tree_map_with_path(_shard_array, pytree)
