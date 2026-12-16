"""Tests for mesh initialization and sharding decisions."""

import jax
import jax.numpy as jnp
import pytest

import optimist.training.sharding as sharding


def test_initialize_mesh_skips_distributed_initialization_off_tpu(monkeypatch):
    expected_mesh = object()
    monkeypatch.setattr(
        jax.distributed,
        "initialize",
        lambda **kwargs: pytest.fail(f"distributed initialization must not run: {kwargs}"),
    )
    monkeypatch.setattr(sharding, "make_mesh", lambda num_fsdp_devices, num_tensor_devices: expected_mesh)

    mesh = sharding.initialize_mesh(
        tpu_run=False,
        checkpoint_base_dir="/tmp/checkpoints",
        num_fsdp_devices=4,
        num_tensor_devices=2,
    )

    assert mesh is expected_mesh


def test_initialize_mesh_initializes_tpu_runtime(monkeypatch):
    monkeypatch.delenv("JAX_NUM_PROCESSES", raising=False)
    monkeypatch.delenv("JAX_PROCESS_ID", raising=False)
    events = []
    expected_mesh = object()
    monkeypatch.setattr(jax.distributed, "initialize", lambda **kwargs: events.append(("initialize", kwargs)))
    monkeypatch.setattr(
        sharding,
        "make_mesh",
        lambda num_fsdp_devices, num_tensor_devices: (
            events.append(("mesh", num_fsdp_devices, num_tensor_devices)) or expected_mesh
        ),
    )

    mesh = sharding.initialize_mesh(
        tpu_run=True,
        checkpoint_base_dir="gs://bucket/checkpoints",
        num_fsdp_devices=8,
        num_tensor_devices=4,
    )

    assert mesh is expected_mesh
    assert [event[0] for event in events] == ["initialize", "mesh"]
    initialize_kwargs = events[0][1]
    assert initialize_kwargs["num_processes"] is None
    assert initialize_kwargs["process_id"] is None
    assert events[1] == ("mesh", 8, 4)


def test_initialize_mesh_rejects_local_tpu_checkpoint_root_before_initialization(monkeypatch):
    monkeypatch.setattr(
        jax.distributed,
        "initialize",
        lambda **kwargs: pytest.fail(f"distributed initialization must not run: {kwargs}"),
    )

    with pytest.raises(ValueError, match="require GCS checkpoint_base_dir"):
        sharding.initialize_mesh(
            tpu_run=True,
            checkpoint_base_dir="/tmp/checkpoints",
            num_fsdp_devices=8,
        )


@pytest.fixture(name="mesh", scope="module")
def mesh_fixture() -> jax.sharding.AbstractMesh:
    # Sharding decisions depend only on the mesh shape, so an abstract mesh tests them on any host
    # regardless of how many devices the already-initialized backend exposes.
    axis_names = (sharding.BATCH_AXIS, sharding.FSDP_AXIS, sharding.TENSOR_AXIS)
    return jax.sharding.AbstractMesh((1, 4, 1), axis_names, axis_types=(jax.sharding.AxisType.Auto,) * 3)


def test_fsdp_sharding_shards_large_divisible_arrays(mesh: jax.sharding.AbstractMesh):
    tree = {"blocks": {"w": jax.ShapeDtypeStruct((3072, 4096), jnp.bfloat16)}}
    spec = sharding.fsdp_sharding(tree, mesh)["blocks"]["w"].spec
    assert sharding.FSDP_AXIS in spec


def test_fsdp_sharding_replicates_small_and_1d_arrays(mesh: jax.sharding.AbstractMesh):
    tree = {
        "bias": jax.ShapeDtypeStruct((4096,), jnp.float32),
        "small": jax.ShapeDtypeStruct((64, 64), jnp.float32),
    }
    result = sharding.fsdp_sharding(tree, mesh)
    assert result["bias"].spec == jax.sharding.PartitionSpec()
    assert result["small"].spec == jax.sharding.PartitionSpec()


def test_replicate_path_regex_exempts_matching_subtree(mesh: jax.sharding.AbstractMesh):
    # Both arrays are large enough to be sharded by default (the VAE-like kernel is ~5.5 MiB).
    tree = {
        "params": {
            "vae": {"encoder": {"kernel": jax.ShapeDtypeStruct((3, 3, 3, 320, 320), jnp.bfloat16)}},
            "blocks": {"w": jax.ShapeDtypeStruct((3072, 4096), jnp.bfloat16)},
        }
    }

    default_sharding = sharding.fsdp_sharding(tree, mesh)
    assert sharding.FSDP_AXIS in default_sharding["params"]["vae"]["encoder"]["kernel"].spec

    exempted = sharding.fsdp_sharding(tree, mesh, replicate_path_regex=".*vae.*")
    assert exempted["params"]["vae"]["encoder"]["kernel"].spec == jax.sharding.PartitionSpec()
    assert sharding.FSDP_AXIS in exempted["params"]["blocks"]["w"].spec


def test_micro_batch_sharding_constraint_is_identity_without_a_mesh():
    micro_batches = jnp.zeros((4, 2, 3))

    assert sharding.micro_batch_sharding_constraint(micro_batches) is micro_batches


def test_micro_batch_sharding_constraint_shards_the_row_axis_over_the_data_axes():
    mesh = sharding.make_mesh(1)

    with sharding.set_mesh(mesh):
        jaxpr = jax.make_jaxpr(sharding.micro_batch_sharding_constraint)(jnp.zeros((4, 2, 3)))

    constraint_equations = [equation for equation in jaxpr.eqns if equation.primitive.name == "sharding_constraint"]
    assert len(constraint_equations) == 1
    assert constraint_equations[0].params["sharding"].spec == jax.sharding.PartitionSpec(None, sharding.DATA_AXIS)


@pytest.mark.parametrize(
    ("mesh_shape", "expected_width"),
    [
        ({"batch": 16, "fsdp": 1, "tensor": 1}, 16),
        ({"batch": 1, "fsdp": 16, "tensor": 1}, 16),
        ({"batch": 2, "fsdp": 4, "tensor": 2}, 8),
    ],
)
def test_data_parallel_width_is_the_batch_and_fsdp_product(mesh_shape, expected_width):
    class _Mesh:
        shape = mesh_shape

    assert sharding.data_parallel_width(_Mesh()) == expected_width


def test_num_active_data_shards_is_none_without_a_mesh_and_the_data_width_with_one():
    assert sharding.num_active_data_shards() is None

    mesh = sharding.make_mesh(1)
    with sharding.set_mesh(mesh):
        assert sharding.num_active_data_shards() == sharding.data_parallel_width(mesh)


def test_prefer_leading_axis_breaks_size_ties_toward_the_leading_axis(mesh: jax.sharding.AbstractMesh):
    tree = {
        "square": jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16),
        "wide": jax.ShapeDtypeStruct((1024, 8192), jnp.bfloat16),
    }

    default_sharding = sharding.fsdp_sharding(tree, mesh)
    assert default_sharding["square"].spec == jax.sharding.PartitionSpec(None, sharding.FSDP_AXIS)

    leading = sharding.fsdp_sharding(tree, mesh, prefer_leading_axis=True)
    assert leading["square"].spec == jax.sharding.PartitionSpec(sharding.FSDP_AXIS, None)
    assert leading["wide"].spec == jax.sharding.PartitionSpec(None, sharding.FSDP_AXIS)
