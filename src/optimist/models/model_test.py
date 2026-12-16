import jax.numpy as jnp
import pytest

from optimist.models import model as _model


@pytest.mark.parametrize(
    ("embeddings_name", "mask_name"),
    [
        ("text_embeddings", "text_embeddings_mask"),
        ("negative_text_embeddings", "negative_text_embeddings_mask"),
    ],
)
def test_observation_requires_text_embeddings_and_mask_together(embeddings_name, mask_name):
    base = {"images": {}, "image_masks": {}, "state": jnp.zeros((1, 1), dtype=jnp.float32)}
    embeddings = jnp.zeros((1, 3, 4), dtype=jnp.float32)
    mask = jnp.ones((1, 3), dtype=jnp.bool_)

    with pytest.raises(ValueError, match=f"{embeddings_name} and {mask_name} must be provided together"):
        _model.Observation(**base, **{embeddings_name: embeddings})
    with pytest.raises(ValueError, match=f"{embeddings_name} and {mask_name} must be provided together"):
        _model.Observation(**base, **{mask_name: mask})


def test_observation_state_history_is_pad_requires_a_state_history():
    base = {"images": {}, "image_masks": {}, "state": jnp.zeros((2, 16), dtype=jnp.float32)}
    history = jnp.zeros((2, 3, 16), dtype=jnp.float32)
    is_pad = jnp.asarray([[True, False, False], [True, True, False]])

    with pytest.raises(ValueError, match="state_history_is_pad requires state_history"):
        _model.Observation(**base, state_history_is_pad=is_pad)

    assert _model.Observation(**base, state_history=history).state_history_is_pad is None
    observation = _model.Observation(**base, state_history=history, state_history_is_pad=is_pad)
    assert observation.state_history_is_pad is is_pad
