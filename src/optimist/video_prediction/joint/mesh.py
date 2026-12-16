"""The maxdiffusion device mesh and logical-axis rules of the joint video models."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import flax.linen.partitioning as _nn_partitioning
import jax
from jax.experimental import mesh_utils

from optimist.training import sharding as _sharding

if TYPE_CHECKING:
    from optimist.video_prediction.joint.config import JointVideoModelConfig


# maxdiffusion annotates tensors with logical axis names (`activation_batch`,
# `embed`, `heads`, `conv_batch`, ...) and resolves them via
# `flax.linen.partitioning.logical_to_mesh_axes(...)` inside its attention
# modules and via `with_logical_partitioning(...)` inside kernel/bias
# initializers. Without an active `axis_rules` context, every logical name
# resolves to None (replicated), and attention activations OOM the backbone
# on v5e even at small batch sizes. The rules below map maxdiffusion's
# vocabulary onto optimist's training-mesh axes `(batch, fsdp, tensor)`; "batch-like" names shard
# across the batch/fsdp axes (per-chip batch of 1 on a full-FSDP mesh), the
# attention-head axes shard across `tensor`, and the rest fall through to
# replicated.
MAXDIFFUSION_LOGICAL_AXIS_RULES: tuple[tuple[str, object], ...] = (
    ("activation_batch", (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS)),
    ("activation_length", None),
    ("activation_kv_length", None),
    ("activation_heads", _sharding.TENSOR_AXIS),
    ("activation_self_attn_heads", _sharding.TENSOR_AXIS),
    ("activation_self_attn_q_length", None),
    ("activation_self_attn_kv_length", None),
    ("activation_cross_attn_heads", _sharding.TENSOR_AXIS),
    ("activation_cross_attn_q_length", None),
    ("activation_cross_attn_kv_length", None),
    ("batch", (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS)),
    ("conv_batch", (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS)),
    ("embed", _sharding.FSDP_AXIS),
    ("heads", None),
    ("mlp", None),
    ("norm", None),
    ("out_channels", None),
    ("conv_out", None),
)


def with_maxdiffusion_axis_rules(method):
    """Install `MAXDIFFUSION_LOGICAL_AXIS_RULES` for the duration of `method`.

    Wrap every entry point that traces maxdiffusion code (model construction,
    forward, generation, VAE recon) so logical axis names resolve to real mesh
    axes during init and tracing.
    """

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with _nn_partitioning.axis_rules(MAXDIFFUSION_LOGICAL_AXIS_RULES):
            return method(*args, **kwargs)

    return wrapper


def _resolve_parallelism(parallelism_per_axis: tuple[int, ...], total_devices: int) -> tuple[int, ...]:
    """Replace the one allowed -1 (auto-fill) axis size with the device count left over by the explicit sizes."""
    product_of_explicit_axes = 1
    num_auto_fill_axes = 0
    for axis_size in parallelism_per_axis:
        if axis_size < 0:
            num_auto_fill_axes += 1
        else:
            product_of_explicit_axes *= axis_size
    if num_auto_fill_axes == 0:
        return parallelism_per_axis
    if num_auto_fill_axes > 1:
        raise ValueError(f"At most one parallelism axis can be -1 (auto-fill). Got {parallelism_per_axis}.")
    auto_fill_size, leftover = divmod(total_devices, product_of_explicit_axes)
    if leftover != 0:
        raise ValueError(
            f"total_devices ({total_devices}) not divisible by product of explicit axes "
            f"({product_of_explicit_axes}) in {parallelism_per_axis}."
        )
    return tuple(auto_fill_size if axis_size < 0 else axis_size for axis_size in parallelism_per_axis)


def build_maxdiffusion_mesh(config: JointVideoModelConfig) -> jax.sharding.Mesh:
    """The mesh maxdiffusion modules shard over: `config.mesh_axes`, sized by `ici_{data,fsdp,context,tensor}_parallelism`.

    The sizes match `mesh_axes` by position; one size of -1 takes the device count the others leave.
    """
    devices = jax.devices()
    ici = (
        config.ici_data_parallelism,
        config.ici_fsdp_parallelism,
        config.ici_context_parallelism,
        config.ici_tensor_parallelism,
    )
    resolved = _resolve_parallelism(ici, len(devices))
    device_array = mesh_utils.create_device_mesh(resolved, devices)
    return jax.sharding.Mesh(device_array, config.mesh_axes)
