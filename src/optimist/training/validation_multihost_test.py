"""Multi-process regression tests for validation and serving.

`predict_values_for_trajectory` only takes its cross-host branch (globally
sharded inputs + `process_allgather`) when `jax.process_count() > 1`, so a
single-process test structurally cannot cover it. These tests spawn real
processes on the CPU backend and wire them together with
`jax.distributed.initialize`, reproducing the multi-host TPU shape:

- the gather of the value output must accept a global non-fully-addressable
  array (regression: `process_allgather` with the default `tiled=False` raised
  `ValueError: Gathering global non-fully-addressable arrays only supports
  tiled=True` on a v5e-32 pod), and
- `_shard_batch` must place trajectory rows at their global indices regardless
  of the mesh's flattened device order (regression: per-process block slicing
  silently permuted the trajectory on meshes whose device order interleaves
  processes, scrambling the validation plots without any error).

This module deliberately does NOT import jax: the parent stays a plain
subprocess launcher so pytest collection never initializes a JAX backend (on
some machines that hangs probing for TPU metadata). Each child process gets
`JAX_PLATFORMS=cpu` via its environment.
"""

import json
import os
import socket
import subprocess
import sys
from unittest import mock

import pytest

NUM_PROCESSES = 2
DEVICES_PER_PROCESS = 4
TRAJ_LEN = 20
VAL_BATCH_SIZE = 8
WORKER_TIMEOUT_SECONDS = 120  # A desynced collective must fail the test, not wedge the suite.


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def worker_results() -> list[dict]:
    port = _free_port()
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={DEVICES_PER_PROCESS}",
    }
    procs = [
        subprocess.Popen(
            [sys.executable, __file__, str(process_id), str(NUM_PROCESSES), str(port)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for process_id in range(NUM_PROCESSES)
    ]
    results = []
    # The finally-kill covers every failure path, not just the timeout: worker 0
    # hosts the jax.distributed coordinator, so leaving a sibling running would
    # orphan it inside initialize() for its full 300s timeout.
    try:
        for proc in procs:
            try:
                stdout, stderr = proc.communicate(timeout=WORKER_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                pytest.fail(
                    f"multi-process worker did not finish within {WORKER_TIMEOUT_SECONDS}s — "
                    "a process most likely entered a collective the others skipped."
                )
            assert proc.returncode == 0, f"worker failed:\n{stderr[-4000:]}"
            # The CPU collectives runtime (Gloo) writes its own lines to stdout, so
            # the result line is tagged rather than assumed to be last.
            result_line = next((line for line in reversed(stdout.splitlines()) if line.startswith("RESULT ")), None)
            assert result_line is not None, f"worker emitted no RESULT line:\n{stdout[-2000:]}"
            results.append(json.loads(result_line[len("RESULT ") :]))
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    return results


def test_predict_values_for_trajectory_gathers_global_arrays(worker_results: list[dict]):
    """The full trajectory must come back on every process, in trajectory order.

    The stub value function returns `state[:, 0]`, which is `arange(TRAJ_LEN)`,
    so any dropped, duplicated, or permuted row changes the result. Covers the
    chunked loop including the padded tail chunk (20 rows, batch size 8).
    """
    for result in worker_results:
        assert result["process_count"] == NUM_PROCESSES
        assert result["values"] == [float(i) for i in range(TRAJ_LEN)]


def test_policy_preserves_batched_random_keys_on_a_global_mesh(worker_results: list[dict]):
    for result in worker_results:
        assert result["placed_key_words"] == result["original_key_words"]
        assert result["placed_key_words"] == worker_results[0]["placed_key_words"]


def test_frozen_vae_restores_dropout_keys_on_all_processes(worker_results: list[dict]):
    for result in worker_results:
        assert result["vae_key_words"] == result["expected_vae_key_words"]
        assert result["vae_key_words"] == worker_results[0]["vae_key_words"]


def test_shard_batch_is_device_order_independent(worker_results: list[dict]):
    """`_shard_batch` + allgather must round-trip on a process-interleaved mesh.

    `jax.make_array_from_process_local_data` maps local data to each process's
    sorted addressable slices, so handing it per-process blocks is only correct
    on meshes whose flattened device order is process-contiguous — an ordering
    no one guarantees. The round-trip must hold on a mesh where it is violated.
    """
    for result in worker_results:
        assert result["interleaved_roundtrip"] == [float(i) for i in range(2 * DEVICES_PER_PROCESS)]


# =============================================================================
# Child process entry point (runs under jax.distributed, CPU backend).
# =============================================================================


def _worker_main(process_id: int, num_processes: int, port: int) -> None:
    import jax

    jax.distributed.initialize(
        coordinator_address=f"localhost:{port}",
        num_processes=num_processes,
        process_id=process_id,
    )

    from flax import nnx
    import jax.experimental.multihost_utils as mhu
    import numpy as np

    import optimist.policies.policy as _policy
    import optimist.training.checkpoints as _checkpoints
    import optimist.training.sharding as sharding
    import optimist.training.validation as _validation

    class _StubValueFunction(nnx.Module):
        """Returns state[:, 0] so a wrong process/device ordering is visible."""

        def compute_value(self, observation, action=None, *, rng=None):
            del action, rng
            return observation.state[:, 0].astype(jax.numpy.float32)

    mesh = sharding.make_mesh(jax.device_count())
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))

    state_dim = 3
    traj = {
        "state": np.tile(np.arange(TRAJ_LEN, dtype=np.float32)[:, None], (1, state_dim)),
        "next_state": np.zeros((TRAJ_LEN, state_dim), dtype=np.float32),
        "actions": np.zeros((TRAJ_LEN, 2, 4), dtype=np.float32),
        "next_actions": np.zeros((TRAJ_LEN, 2, 4), dtype=np.float32),
        "reward": np.zeros((TRAJ_LEN,), dtype=np.float32),
        "mc_return": np.arange(TRAJ_LEN, dtype=np.float32),
        "termination": np.zeros((TRAJ_LEN,), dtype=bool),
        "truncation": np.zeros((TRAJ_LEN,), dtype=bool),
    }

    with sharding.set_mesh(mesh):
        values = _validation.predict_values_for_trajectory(
            _StubValueFunction(),
            traj,
            data_sharding=data_sharding,
            val_batch_size=VAL_BATCH_SIZE,
        )[:TRAJ_LEN]

    # Rebuild the mesh with the flattened device order interleaving the two
    # processes ([p0, p1, p0, p1, ...]) — the ordering under which per-process
    # block slicing in _shard_batch used to permute the batch.
    devices = jax.devices()
    half = len(devices) // 2
    interleaved = [device for pair in zip(devices[:half], devices[half:], strict=True) for device in pair]
    interleaved_mesh = jax.sharding.Mesh(
        np.array(interleaved).reshape(1, len(devices)),
        (sharding.BATCH_AXIS, sharding.FSDP_AXIS),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    # Without this guard the test can silently become vacuous: on a
    # process-contiguous mesh the old block-slicing code was also correct, so the
    # round-trip would pass while exercising nothing.
    interleaved_process_order = [d.process_index for d in interleaved_mesh.devices.flatten()]
    if interleaved_process_order == sorted(interleaved_process_order):
        raise AssertionError(
            f"Interleaved mesh is process-contiguous ({interleaved_process_order}); "
            "the regression this test guards cannot manifest on it."
        )
    interleaved_sharding = jax.sharding.NamedSharding(interleaved_mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    probe = {
        "mc_return": np.arange(len(devices), dtype=np.float32),
        "x": np.arange(len(devices), dtype=np.float32),
    }
    sharded = _validation._shard_batch(probe, interleaved_sharding)
    roundtrip = np.asarray(mhu.process_allgather(sharded["x"], tiled=True))

    serving_mesh = _policy.make_inference_mesh(num_tensor_devices=jax.device_count())
    replicated = jax.sharding.NamedSharding(serving_mesh, jax.sharding.PartitionSpec())
    keys = jax.random.split(jax.random.key(42), 3)
    model = nnx.Module()
    model.keys = nnx.Param(jax.make_array_from_process_local_data(replicated, keys, keys.shape))
    policy = _policy.Policy(model, mesh=serving_mesh)
    placed = policy._model.keys.get_value()
    assert placed.dtype == keys.dtype
    assert placed.sharding.is_equivalent_to(replicated, placed.ndim)
    assert not placed.is_fully_addressable

    vae_shape = jax.eval_shape(lambda: nnx.state(nnx.Dropout(0.0, rngs=nnx.Rngs(0))))
    vae_placement = jax.tree.map(lambda _: replicated, vae_shape)
    with (
        sharding.set_mesh(serving_mesh),
        mock.patch.object(_checkpoints._weight_loaders, "load_frozen_vae_params", return_value={}),
    ):
        restored = _checkpoints._load_and_place_frozen_vae_params("unused", vae_shape, vae_placement)
    (vae_key,) = jax.tree.leaves(restored.filter(nnx.RngKey))
    assert not vae_key.is_fully_addressable
    assert vae_key.sharding.is_equivalent_to(replicated, vae_key.ndim)
    expected_key = jax.random.split(jax.random.key(0), vae_key.shape)

    print(
        "RESULT "
        + json.dumps(
            {
                "process_count": jax.process_count(),
                "device_count": jax.device_count(),
                "vae_key_words": np.asarray(jax.random.key_data(vae_key)).tolist(),
                "expected_vae_key_words": np.asarray(jax.random.key_data(expected_key)).tolist(),
                "original_key_words": np.asarray(jax.random.key_data(keys)).tolist(),
                "placed_key_words": np.asarray(jax.random.key_data(placed)).tolist(),
                "values": [float(v) for v in values],
                "interleaved_roundtrip": [float(v) for v in roundtrip],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    _worker_main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
