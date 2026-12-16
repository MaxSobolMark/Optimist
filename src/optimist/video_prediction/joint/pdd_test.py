import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.video_prediction.joint import pdd as _pdd


def _config(**overrides) -> _pdd.PddConfig:
    kwargs = {"teacher_params_path": "unused", "negative_text_embeddings_path": "unused", "grid_shift": 10.0}
    kwargs.update(overrides)
    return _pdd.PddConfig(**kwargs)


def test_grid_matches_fastgen_ltx_nodes():
    sigmas = _pdd.sigma_grid(256, 10.0)
    assert sigmas.dtype == np.float64
    assert sigmas.shape == (257,)
    np.testing.assert_allclose(sigmas[[0, 64, 128, 192, 256]], [1.0, 0.9677, 0.9091, 0.7692, 0.0], atol=1e-4)
    assert np.all(np.diff(sigmas) < 0)


def test_block_nodes_balance_the_trained_block_sizes():
    config = _config()
    assert config.block_nodes(4) == [0, 64, 128, 192, 256]
    assert config.block_nodes(8) == [0, 32, 64, 96, 128, 160, 192, 224, 256]
    assert config.num_phases == 8
    with pytest.raises(ValueError, match="trained blocks"):
        config.block_nodes(16)
    with pytest.raises(ValueError, match="trained blocks"):
        config.block_nodes(2)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_intervals": 250}, "multiple of min_block_intervals"),
        ({"max_block_intervals": 16}, "min_block_intervals <= max_block_intervals"),
        ({"grid_shift": 0.0}, "grid_shift"),
        ({"teacher_guidance_scale": 0.0}, "teacher_guidance_scale"),
    ],
)
def test_config_rejects_invalid_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


@pytest.mark.parametrize("missing", ["teacher_params_path", "negative_text_embeddings_path"])
def test_a_student_under_distillation_needs_its_teacher(missing):
    with pytest.raises(ValueError, match="under distillation needs teacher_params_path"):
        _config(**{missing: None})


@pytest.mark.parametrize("given", ["teacher_params_path", "negative_text_embeddings_path"])
def test_a_model_carrying_distilled_heads_has_no_teacher(given):
    with pytest.raises(ValueError, match="has no teacher"):
        _pdd.PddConfig(grid_shift=10.0, distill=False, **{given: "unused"})


def test_a_model_carrying_distilled_heads_keeps_the_grid_its_heads_were_distilled_on():
    distilled = _pdd.PddConfig(grid_shift=10.0, distill=False)

    np.testing.assert_array_equal(distilled.sigma_grid(), _config().sigma_grid())
    assert distilled.block_nodes(4) == _config().block_nodes(4)


def test_only_a_student_under_distillation_distills():
    assert _pdd.distills(_config())
    assert not _pdd.distills(_pdd.PddConfig(grid_shift=10.0, distill=False))
    assert not _pdd.distills(None)


def _heads(num_intervals=6, inner_dim=5, channels=3) -> _pdd.PddHeads:
    heads = _pdd.PddHeads(num_intervals, inner_dim, channels, param_dtype=jnp.float32)
    heads.kernel.value = jax.random.normal(jax.random.key(0), heads.kernel.value.shape)
    heads.bias.value = jax.random.normal(jax.random.key(1), heads.bias.value.shape)
    return heads


def _materialized(hidden, kernel, bias):
    """Every head applied to every row: `[b, heads, tokens, channels]`."""
    return jnp.einsum("bti,nic->bntc", hidden, kernel) + bias[None, :, None, :]


def test_fused_block_projection_equals_the_weighted_sum_of_materialized_heads():
    heads = _heads()
    hidden = jax.random.normal(jax.random.key(2), (3, 4, 5))
    interval_step = jnp.asarray(_pdd.interval_steps(_pdd.sigma_grid(6, 2.0)), dtype=jnp.float32)
    start = jnp.asarray([0, 2, 3])
    end = jnp.asarray([4, 2, 6])  # The second row's block is empty.
    weights = _pdd.block_weights(interval_step, start, end)
    np.testing.assert_array_equal(np.asarray(weights[1]), np.zeros(6))
    expected = jnp.einsum("bn,bntc->btc", weights, _materialized(hidden, heads.kernel.value, heads.bias.value))
    np.testing.assert_allclose(np.asarray(heads.weighted(hidden, weights)), np.asarray(expected), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(heads.weighted(hidden, weights)[1]), np.zeros((4, 3)))


def test_single_head_and_its_gradient_match_the_materialized_oracle():
    heads = _heads()
    hidden = jax.random.normal(jax.random.key(3), (3, 4, 5))
    head_index = jnp.asarray([5, 0, 5])
    target = jax.random.normal(jax.random.key(4), (3, 4, 3))

    def loss(kernel, bias, hidden):
        traced_heads = _pdd.PddHeads(*kernel.shape, param_dtype=jnp.float32)
        traced_heads.kernel.value, traced_heads.bias.value = kernel, bias
        return jnp.mean((traced_heads.single(hidden, head_index) - target) ** 2)

    def oracle(kernel, bias, hidden):
        selected = _materialized(hidden, kernel, bias)[jnp.arange(3), head_index]
        return jnp.mean((selected - target) ** 2)

    args = (heads.kernel.value, heads.bias.value, hidden)
    np.testing.assert_allclose(float(loss(*args)), float(oracle(*args)), rtol=1e-6)
    for got, expected in zip(jax.grad(loss, (0, 1, 2))(*args), jax.grad(oracle, (0, 1, 2))(*args), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=1e-5, atol=1e-6)


def test_tokens_unpatchify_frame_major():
    latent_shape = (2, 3, 4, 2, 5)
    tokens = jnp.arange(2 * 4 * 2 * 5 * 3, dtype=jnp.float32).reshape(2, 40, 3)
    latents = _pdd.tokens_to_latents(tokens, latent_shape)
    assert latents.shape == latent_shape
    # Token (frame 1, row 1, column 2) is index 1*10 + 1*5 + 2.
    np.testing.assert_array_equal(np.asarray(latents[1, :, 1, 1, 2]), np.asarray(tokens[1, 17]))
    with pytest.raises(ValueError, match="unit patch size"):
        _pdd.tokens_to_latents(tokens, (2, 3, 4, 2, 4))


def test_tiled_heads_copy_the_projection_into_every_head():
    kernel = np.arange(6, dtype=np.float32).reshape(2, 3)
    bias = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    heads = _pdd.tiled_heads_from_projection(kernel, bias, 4)
    assert heads["kernel"].shape == (4, 2, 3)
    assert heads["bias"].shape == (4, 3)
    for head in range(4):
        np.testing.assert_array_equal(heads["kernel"][head], kernel)
        np.testing.assert_array_equal(heads["bias"][head], bias)
