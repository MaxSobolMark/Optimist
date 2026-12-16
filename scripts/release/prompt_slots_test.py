"""Compare the prompt rows read from a training bundle and the published serving layout."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import optimist.training.config.configs.ltx as _ltx
from optimist.video_prediction import text_encoder_testing as _text_testing
from optimist.video_prediction.joint import guidance as _guidance
from optimist_core import ltx_prompt_tokens as _tokens
from optimist_data import latent_queue as _queue

pytestmark = pytest.mark.skipif(not _ltx.CONFIGS, reason="requires the optional MaxDiffusion package")


def test_now_next_bundle_and_teacher_read_the_same_rows_as_five_slot_packing(tmp_path):
    video = next(c for c in _ltx.CONFIGS if c.name == _ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    _text_testing.write_tokenizer(tmp_path / "tokenizer")
    tokenizer = _tokens.PromptTokenizer(str(tmp_path / "tokenizer"), video.model.text_seq_len)
    prompts = ("Now: w1. Next: w2.", "Now: w3.")
    latents = len(video.model.latent_prompt_frame_offsets)

    def pack(slots):
        tokenize = _tokens.TokenizeLatentPrompts(tokenizer, slots, forbid_overflow=True)
        samples = [tokenize({"prompt": text, "latent_prompts": (text,) * latents}) for text in prompts]
        return {key: np.stack([s[key] for s in samples]) for key in samples[0] if key != "prompt"}

    reference = pack(5)
    encoded = pack(video.model.num_latent_text_slots)
    batch, _ = _queue.decode_bundle(_queue.encode_bundle(encoded, {}))
    for key in ("text_token_ids", "text_embeddings_mask", "latent_text_slots"):
        np.testing.assert_array_equal(batch[key], reference[key])
    masks = batch["latent_text_masks"]
    np.testing.assert_array_equal(masks, reference["latent_text_masks"][:, :1])
    assert not reference["latent_text_masks"][:, 1:].any()
    negative = jnp.asarray(tokenizer.tokenize(("w4", "w4"))[1])
    negative_masks, slots = _guidance.negative_prompt_latent_text(
        jnp.asarray(masks), jnp.asarray(batch["latent_text_slots"]), negative
    )
    np.testing.assert_array_equal(negative_masks, negative[:, None, :])
    np.testing.assert_array_equal(slots, batch["latent_text_slots"])

    for recipe in _ltx.CONFIGS:
        if recipe.latent_queue is None or recipe.name.endswith("_compute_norm_stats"):
            continue
        assert recipe.data.now_next_prompts, recipe.name
        specs = recipe.model.inputs_spec(batch_size=len(prompts))
        for key in ("text_embeddings_mask", "latent_text_masks", "latent_text_slots"):
            assert specs[key].shape == batch[key].shape, recipe.name


def test_served_action_and_value_models_accept_their_published_prompt_layouts():
    for recipe in _ltx.CONFIGS:
        if recipe.latent_queue is not None:
            continue
        slots = 1 if recipe.model.value_function_config is not None else 5
        spec = recipe.model.inputs_spec()["latent_text_masks"]
        assert spec.shape == (1, slots, recipe.policy_metadata["text_seq_len"]), recipe.name
        assert recipe.policy_metadata["num_latent_text_slots"] == slots, recipe.name


def test_trainer_rejects_incompatible_prompt_bundles_before_yielding_a_batch(tmp_path):
    video = next(c for c in _ltx.CONFIGS if c.name == _ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    wider = dataclasses.replace(video, model=dataclasses.replace(video.model, num_latent_text_slots=5))
    assert wider.video_latent_encoding_fingerprint != video.video_latent_encoding_fingerprint
    queue = _queue.LatentQueueConfig(root=str(tmp_path), num_consumer_hosts=1)
    _queue.LatentBundleWriter(queue, "wide").write(
        {"latent_text_masks": np.ones((1, 5, video.model.text_seq_len), dtype=bool)},
        {"encoding_fingerprint": wider.video_latent_encoding_fingerprint, "samples_per_step": 1, "num_steps": 1},
    )
    loader = _queue.LatentQueueDataLoader(
        queue,
        video.data,
        sharding=jax.sharding.SingleDeviceSharding(jax.local_devices()[0]),
        local_batch_size=1,
        encoding_fingerprint=video.video_latent_encoding_fingerprint,
    )
    with contextlib.closing(loader), pytest.raises(RuntimeError, match="fetching failed") as error:
        next(iter(loader))
    assert "encoded for" in str(error.value.__cause__)
