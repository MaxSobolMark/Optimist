import os

os.environ["JAX_PLATFORMS"] = "cpu"

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import optimist.shared.nnx_utils as nnx_utils


class NumericStringKeyModule(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.mods = nnx.data(
            {
                "1": nnx.Linear(4, 4, rngs=rngs),
                "2": nnx.Linear(4, 4, rngs=rngs),
            }
        )


class AmbiguousNumericKeyModule(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.mods = nnx.data(
            {
                "1": nnx.Linear(4, 4, rngs=rngs),
                "01": nnx.Linear(4, 4, rngs=rngs),
            }
        )


def _create_state(module_cls: type[nnx.Module]) -> nnx.State:
    module = module_cls(rngs=nnx.Rngs(jax.random.PRNGKey(0)))
    _, state = nnx.split(module)
    return state


def test_replace_state_from_pure_dict_numeric_key_compat_partial_update_only_updates_targeted_keys():
    state = _create_state(NumericStringKeyModule)
    original = state.to_pure_dict()

    updated_kernel = jnp.full_like(original["mods"]["1"]["kernel"], 3.0)
    partial_params = {"mods": {"1": {"kernel": updated_kernel}}}

    nnx_utils.replace_state_from_pure_dict_numeric_key_compat(state, partial_params)

    replaced = state.to_pure_dict()
    np.testing.assert_allclose(np.asarray(replaced["mods"]["1"]["kernel"]), np.asarray(updated_kernel))
    np.testing.assert_allclose(np.asarray(replaced["mods"]["2"]["kernel"]), np.asarray(original["mods"]["2"]["kernel"]))


def test_replace_state_from_pure_dict_numeric_key_compat_normalized_fallback_handles_int_to_string_key():
    state = _create_state(NumericStringKeyModule)
    original = state.to_pure_dict()

    updated_kernel = jnp.full_like(original["mods"]["1"]["kernel"], 5.0)
    partial_params = {"mods": {1: {"kernel": updated_kernel}}}

    nnx_utils.replace_state_from_pure_dict_numeric_key_compat(state, partial_params)

    replaced = state.to_pure_dict()
    np.testing.assert_allclose(np.asarray(replaced["mods"]["1"]["kernel"]), np.asarray(updated_kernel))


def test_replace_state_from_pure_dict_numeric_key_compat_ambiguous_normalized_keys_fail_fast():
    state = _create_state(AmbiguousNumericKeyModule)
    updated_kernel = jnp.ones((4, 4), dtype=jnp.float32)
    partial_params = {"mods": {"001": {"kernel": updated_kernel}}}

    with pytest.raises(ValueError, match="Ambiguous normalized state keys"):
        nnx_utils.replace_state_from_pure_dict_numeric_key_compat(state, partial_params)


class OrbaxRoundTripModule(nnx.Module):
    """Model with integer submodule keys and a parameterless normalization layer."""

    def __init__(self, rngs: nnx.Rngs):
        self.blocks = nnx.data([nnx.Linear(4, 4, rngs=rngs), nnx.Linear(4, 4, rngs=rngs)])
        self.norm_out = nnx.LayerNorm(4, use_bias=False, use_scale=False, rngs=rngs)


def _orbax_style_checkpoint_tree(tree):
    """Stringify int dict keys and drop None leaves, as an orbax save/restore does."""
    if not isinstance(tree, dict):
        return tree
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            sub = _orbax_style_checkpoint_tree(value)
            if sub:
                out[str(key) if isinstance(key, int) else key] = sub
        elif value is not None:
            out[str(key) if isinstance(key, int) else key] = value
    return out


def test_load_model_from_params_orbax_round_trip():
    reference = OrbaxRoundTripModule(nnx.Rngs(0))
    _, reference_state = nnx.split(reference)
    checkpoint_tree = _orbax_style_checkpoint_tree(
        jax.tree.map(lambda x: jnp.asarray(x) + 1.0, reference_state.to_pure_dict())
    )
    assert list(checkpoint_tree["blocks"].keys()) == ["0", "1"]
    assert "norm_out" not in checkpoint_tree

    model = nnx_utils.load_model_from_params(lambda rng: OrbaxRoundTripModule(nnx.Rngs(0)), checkpoint_tree)

    np.testing.assert_array_equal(model.blocks[1].kernel.value, np.asarray(reference.blocks[1].kernel.value) + 1.0)
