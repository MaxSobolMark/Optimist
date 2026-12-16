import dataclasses
import hashlib
import json
import logging
import math
import os
import pathlib
import pickle
import subprocess
import sys
import types

import jax
import ml_dtypes
import numpy as np
import pytest

from optimist.policies import policy_config as _policy_config
from optimist.training import sharding as _sharding
from optimist.video_prediction import ltx_text_encoder as _ltx_text_encoder
from optimist.video_prediction import text_encoder_testing as _text_encoder_testing
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import text_embedding_lookup as _text_embedding_lookup
import optimist_core.download as _download

_HIDDEN = _text_encoder_testing.HIDDEN
_NUM_LAYERS = _text_encoder_testing.NUM_LAYERS
_OUT_DIM = _text_encoder_testing.OUT_DIM
_MAX_TOKENS = _text_encoder_testing.MAX_TOKENS
_TEXT_CONFIG = _text_encoder_testing.TEXT_CONFIG
_random_weights = _text_encoder_testing.random_weights
_write_tokenizer = _text_encoder_testing.write_tokenizer
_write_encoder = _text_encoder_testing.write_encoder


# =============================================================================
# A direct NumPy transcription of the HF Gemma 4 text forward and the reference feature math
# (`scripts/encode_ltx25_text_features.py`): one layer at a time, all hidden states stacked.
# =============================================================================


def _np_rms(x: np.ndarray, weight: np.ndarray | None, eps: float = 1e-6) -> np.ndarray:
    normalized = x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)
    return normalized if weight is None else normalized * weight


def _np_rope(x: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    angles = np.arange(x.shape[1])[:, None] * inv_freq[None, :]
    angles = np.concatenate([angles, angles], axis=-1)
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * np.cos(angles)[None, :, None] + rotated * np.sin(angles)[None, :, None]


def _np_reference_features(
    weights: dict[str, np.ndarray], projection: dict[str, np.ndarray], token_ids: list[int]
) -> np.ndarray:
    prefix = "model.language_model."
    ids = np.asarray(token_ids)[None]
    hidden = weights[f"{prefix}embed_tokens.weight"][ids] * math.sqrt(_HIDDEN)
    states = [hidden]
    num_tokens = ids.shape[1]
    causal = np.tril(np.ones((num_tokens, num_tokens), dtype=bool))
    for layer in range(_NUM_LAYERS):

        def weight(name: str, layer: int = layer) -> np.ndarray:
            return weights[_ltx_text_encoder.checkpoint_tensor_name(layer, name)]

        full = _TEXT_CONFIG["layer_types"][layer] == "full_attention"
        head_dim = 16 if full else 8
        num_kv_heads = 1 if full else 2
        if full:
            inv_freq = 1.0 / 1000000.0 ** (np.arange(0, 4, 2) / head_dim)
            inv_freq = np.concatenate([inv_freq, np.zeros(head_dim // 2 - 2)])
        else:
            inv_freq = 1.0 / 10000.0 ** (np.arange(0, head_dim, 2) / head_dim)
        residual = hidden
        x = _np_rms(hidden, weight("input_layernorm"))
        query = (x @ weight("q_proj").T).reshape(1, num_tokens, 4, head_dim)
        key = (x @ weight("k_proj").T).reshape(1, num_tokens, num_kv_heads, head_dim)
        value = key if full else (x @ weight("v_proj").T).reshape(1, num_tokens, num_kv_heads, head_dim)
        query = _np_rope(_np_rms(query, weight("q_norm")), inv_freq)
        key = _np_rope(_np_rms(key, weight("k_norm")), inv_freq)
        value = _np_rms(value, None)
        repeat = 4 // num_kv_heads
        key = np.repeat(key, repeat, axis=2)
        value = np.repeat(value, repeat, axis=2)
        logits = np.einsum("bthd,bshd->bhts", query, key)
        logits = np.where(causal, logits, -np.inf)
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        attended = np.einsum("bhts,bshd->bthd", probs, value).reshape(1, num_tokens, 4 * head_dim)
        hidden = residual + _np_rms(attended @ weight("o_proj").T, weight("post_attention_layernorm"))
        residual = hidden
        x = _np_rms(hidden, weight("pre_feedforward_layernorm"))
        gate = x @ weight("gate_proj").T
        gelu = 0.5 * gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate**3)))
        mlp = (gelu * (x @ weight("up_proj").T)) @ weight("down_proj").T
        hidden = (residual + _np_rms(mlp, weight("post_feedforward_layernorm"))) * weight("layer_scalar")
        states.append(hidden)
    states[-1] = _np_rms(hidden, weights[f"{prefix}norm.weight"])
    stacked = np.stack([state[0] for state in states], axis=-1)
    stacked = stacked / np.sqrt(np.mean(stacked**2, axis=1, keepdims=True) + 1e-6)
    flat = stacked.reshape(num_tokens, _HIDDEN * len(states)) * math.sqrt(_OUT_DIM / _HIDDEN)
    return flat @ projection["kernel"] + projection["bias"]


def _single_device_mesh() -> jax.sharding.Mesh:
    return jax.sharding.Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1, 1),
        (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS, _sharding.TENSOR_AXIS),
    )


@pytest.fixture(scope="module")
def tiny_encoder(tmp_path_factory) -> _ltx_text_encoder.OnlineLtxTextEncoder:
    config = _write_encoder(tmp_path_factory.mktemp("tiny_gemma"))
    return _ltx_text_encoder.OnlineLtxTextEncoder(config, _single_device_mesh())


def test_tokenize_right_pads_and_masks(tiny_encoder):
    token_ids, token_mask = tiny_encoder.tokenizer.tokenize(["w1 w2 w3", "  w4  "])
    assert token_ids.dtype == np.int32
    assert token_ids.shape == token_mask.shape == (2, _MAX_TOKENS)
    np.testing.assert_array_equal(token_ids[0, :4], [2, 5, 6, 7])
    np.testing.assert_array_equal(token_ids[1, :2], [2, 8])
    assert (token_ids[0, 4:] == 0).all()
    assert (token_ids[1, 2:] == 0).all()
    np.testing.assert_array_equal(token_mask.sum(axis=1), [4, 2])
    assert len(tiny_encoder.tokenizer.token_ids("w1 w2 w3")) == 4


def test_tokenize_rejects_prompts_longer_than_the_context(tiny_encoder):
    with pytest.raises(ValueError, match="more than max_tokens"):
        tiny_encoder.tokenizer.tokenize([" ".join(["w1"] * _MAX_TOKENS)])


def test_tokenize_latent_prompts_packs_like_the_embedding_lookup(tiny_encoder):
    transform = pickle.loads(pickle.dumps(_ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3)))
    sample = transform(
        {"prompt": np.asarray("w1 w2"), "latent_prompts": ("w1 w2", "w3", " w3", "w4"), "verbatim_prompts": True}
    )
    assert set(sample) == {"prompt", "text_token_ids", "text_embeddings_mask", "latent_text_masks", "latent_text_slots"}
    np.testing.assert_array_equal(sample["text_token_ids"], [2, 5, 6, 2, 7, 2, 8, 0])
    np.testing.assert_array_equal(sample["latent_text_slots"], [0, 1, 1, 2])
    np.testing.assert_array_equal(sample["latent_text_masks"].sum(axis=1), [3, 2, 2])
    np.testing.assert_array_equal(sample["text_embeddings_mask"], sample["latent_text_masks"][0])
    # Without a free slot, or without room for its tokens, a latent reads the previous latent's prompt.
    two_slots = _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 2)
    sample = two_slots({"prompt": "w1 w2", "latent_prompts": ("w3", "w4", "w1 w2")})
    np.testing.assert_array_equal(sample["latent_text_slots"], [1, 1, 0])
    sample = transform({"prompt": "w1 w2", "latent_prompts": ("w3 w4 w5 w6", "w7")})
    np.testing.assert_array_equal(sample["latent_text_slots"], [1, 1])
    assert not sample["latent_text_masks"][2].any()


def test_packed_prompts_encode_as_if_alone(tiny_encoder):
    prompts = ("w1 w2", "w3", "w4 w5")
    sample = _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3)(
        {"prompt": prompts[0], "latent_prompts": prompts[1:]}
    )
    batch = {key: np.asarray(sample[key])[None] for key in sample if key != "prompt"}
    attached = tiny_encoder.attach_packed_text_embeddings({**batch, "state": np.zeros((1, 3))})
    assert set(attached) == {
        "text_embeddings",
        "text_embeddings_mask",
        "latent_text_masks",
        "latent_text_slots",
        "state",
    }
    packed = np.asarray(attached["text_embeddings"]).astype(np.float32)[0]
    alone, _ = tiny_encoder.encode_prompts(list(prompts))
    alone = np.asarray(alone).astype(np.float32)
    for slot, prompt in enumerate(prompts):
        rows = sample["latent_text_masks"][slot]
        num_tokens = len(tiny_encoder.tokenizer.token_ids(prompt))
        np.testing.assert_allclose(packed[rows], alone[slot, :num_tokens], rtol=1e-4, atol=1e-4)
    assert (packed[~sample["latent_text_masks"].any(axis=0)] == 0).all()


def test_encode_matches_a_numpy_transcription_of_the_reference(tiny_encoder, tmp_path):
    weights = _random_weights(0)
    with np.load(tiny_encoder.config.projection_path) as projection_file:
        projection = dict(projection_file)
    prompts = ["w1 w2 w3 w4 w5", "w9", "w10 w11 w12 w13 w14 w15 w16"]
    embeddings, mask = tiny_encoder.encode_prompts(prompts)
    embeddings = np.asarray(embeddings).astype(np.float32)
    mask = np.asarray(mask)
    assert embeddings.shape == (3, _MAX_TOKENS, _OUT_DIM)
    for row, prompt in enumerate(prompts):
        token_ids = tiny_encoder.tokenizer.token_ids(prompt)
        expected = _np_reference_features(weights, projection, token_ids)
        np.testing.assert_array_equal(mask[row], np.arange(_MAX_TOKENS) < len(token_ids))
        np.testing.assert_allclose(embeddings[row, : len(token_ids)], expected, rtol=1e-2, atol=1e-2)
        assert (embeddings[row, len(token_ids) :] == 0).all()


def test_features_do_not_depend_on_batch_padding(tiny_encoder):
    alone, _ = tiny_encoder.encode_prompts(["w1 w2"])
    batched, _ = tiny_encoder.encode_prompts(["w1 w2", "w3 w4 w5 w6 w7 w8"])
    np.testing.assert_allclose(np.asarray(alone)[0], np.asarray(batched)[0], rtol=1e-2, atol=1e-2)


def test_bfloat16_checkpoint_loads_in_bfloat16(tmp_path):
    config = _write_encoder(tmp_path, dtype=ml_dtypes.bfloat16)
    encoder = _ltx_text_encoder.OnlineLtxTextEncoder(
        dataclasses.replace(config, dtype="bfloat16"), _single_device_mesh()
    )
    assert encoder.params["sliding"]["q_proj"].dtype == jax.numpy.bfloat16
    assert encoder.params["projection_layers"].dtype == jax.numpy.float32
    embeddings, _ = encoder.encode_prompts(["w1 w2 w3"])
    assert embeddings.dtype == jax.numpy.bfloat16
    assert np.isfinite(np.asarray(embeddings).astype(np.float32)).all()


def test_rejects_unported_gemma_configs():
    with pytest.raises(ValueError, match="num_kv_shared_layers"):
        _ltx_text_encoder.GemmaTextSpec.from_text_config({**_TEXT_CONFIG, "num_kv_shared_layers": 2})
    with pytest.raises(ValueError, match="groups"):
        _ltx_text_encoder.GemmaTextSpec.from_text_config(
            {**_TEXT_CONFIG, "layer_types": ["sliding_attention", "full_attention", "full_attention", "full_attention"]}
        )


_SHARDED_NUM_DEVICES = 8


def _print_sharded_features(root: str) -> None:
    """Encode the same prompts on one device and sharded over 8, and print the max difference as JSON."""
    # The tiny weights would otherwise all fall under the replication threshold; the per-layer scalars stay under it.
    _ltx_text_encoder._MIN_SHARDED_BYTES = 64

    config = _ltx_prompt_tokens.LtxTextEncoderConfig(
        encoder_path=root, projection_path=f"{root}/text_projection.npz", max_tokens=_MAX_TOKENS, dtype="float32"
    )
    prompts = [" ".join(f"w{word}" for word in range(1 + index % 6)) for index in range(_SHARDED_NUM_DEVICES)]
    single = _ltx_text_encoder.OnlineLtxTextEncoder(config, _single_device_mesh())
    mesh = _sharding.make_mesh(num_fsdp_devices=_SHARDED_NUM_DEVICES)
    sharded = _ltx_text_encoder.OnlineLtxTextEncoder(config, mesh)
    with _sharding.set_mesh(mesh):
        sharded_embeddings, _ = sharded.encode_prompts(prompts)
    single_embeddings, _ = single.encode_prompts(prompts)
    kernel_sharding = sharded.params["sliding"]["gate_proj"].sharding
    report = {
        "max_abs_diff": float(
            np.abs(np.asarray(sharded_embeddings, np.float32) - np.asarray(single_embeddings, np.float32)).max()
        ),
        "gate_proj_spec": str(kernel_sharding.spec),
        "embed_spec": str(sharded.params["embed"].sharding.spec),
        "num_devices": len(sharded_embeddings.sharding.device_set),
    }
    print(json.dumps(report))


_TENSOR_PARALLEL_NUM_DEVICES = 2


def _print_tensor_parallel_features(root: str) -> None:
    """Encode packed prompts as the serving encoder does, tensor-parallel over 2 devices, and as the trainer does on
    one device, and print the max difference and the layout as JSON."""
    _ltx_text_encoder._MIN_SHARDED_BYTES = 64
    config = _ltx_prompt_tokens.LtxTextEncoderConfig(
        encoder_path=root, projection_path=f"{root}/text_projection.npz", max_tokens=_MAX_TOKENS, dtype="float32"
    )
    training_encoder = _ltx_text_encoder.OnlineLtxTextEncoder(config, _single_device_mesh())
    sample = _ltx_prompt_tokens.TokenizeLatentPrompts(training_encoder.tokenizer, 3)(
        {"prompt": "w1 w2", "latent_prompts": ("w3", "w3", "w4 w5")}
    )
    batch = {
        key: sample[key][None]
        for key in (_text_embedding_lookup.TEXT_TOKEN_IDS_KEY, _text_embedding_lookup.LATENT_TEXT_MASKS_KEY)
    }
    devices = jax.devices()[:_TENSOR_PARALLEL_NUM_DEVICES]
    serving_encoder = _ltx_text_encoder.OnlineLtxTextEncoder(
        config, _ltx_text_encoder.serving_text_mesh(devices), tensor_parallel=True
    )
    served = serving_encoder.attach_packed_text_embeddings(dict(batch))[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY]
    trained = training_encoder.attach_packed_text_embeddings(dict(batch))[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY]
    layers = serving_encoder.params
    print(
        json.dumps(
            {
                "max_abs_diff": float(np.abs(np.asarray(served, np.float32) - np.asarray(trained, np.float32)).max()),
                "max_abs_feature": float(np.abs(np.asarray(trained, np.float32)).max()),
                "q_proj_spec": str(layers["sliding"]["q_proj"].sharding.spec),
                "o_proj_spec": str(layers["sliding"]["o_proj"].sharding.spec),
                "sliding_k_proj_spec": str(layers["sliding"]["k_proj"].sharding.spec),
                "full_k_proj_spec": str(layers["full"]["k_proj"].sharding.spec),
                "down_proj_spec": str(layers["full"]["down_proj"].sharding.spec),
                "projection_spec": str(layers["projection_layers"].sharding.spec),
            }
        )
    )


def test_the_tensor_parallel_serving_encoder_gives_the_features_the_training_encoder_does(tmp_path):
    _write_encoder(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import optimist.video_prediction.ltx_text_encoder_test as test_module; "
            f"test_module._print_tensor_parallel_features({str(tmp_path)!r})",
        ],
        env={
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": f"--xla_force_host_platform_device_count={_TENSOR_PARALLEL_NUM_DEVICES}",
        },
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    every_device = (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS, _sharding.TENSOR_AXIS)

    def spec(*partition) -> str:
        return str(jax.sharding.PartitionSpec(*partition))

    # Heads and MLP columns split over the devices, with the single shared key head of full attention replicated.
    assert report["q_proj_spec"] == spec(None, None, every_device, None)
    assert report["sliding_k_proj_spec"] == spec(None, None, every_device, None)
    assert report["o_proj_spec"] == spec(None, None, None, every_device)
    assert report["down_proj_spec"] == spec(None, None, every_device)
    assert report["full_k_proj_spec"] == spec()
    assert report["projection_spec"] == spec(None, None, None, every_device)
    assert report["max_abs_diff"] < 1e-5 * max(1.0, report["max_abs_feature"])


def test_large_weight_that_cannot_shard_is_an_error():
    # Only the device count matters before the error, so a stand-in mesh of three devices serves.
    mesh = types.SimpleNamespace(devices=np.empty(3), axis_names=("data",))
    with pytest.raises(ValueError, match="divides over the mesh's 3 devices"):
        _ltx_text_encoder._weight_sharding((1024, 1024), np.float32, mesh, num_stacked_dims=0)


def test_encode_sharded_over_devices_matches_one_device(tmp_path):
    _write_encoder(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import optimist.video_prediction.ltx_text_encoder_test as test_module; "
            f"test_module._print_sharded_features({str(tmp_path)!r})",
        ],
        env={
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "XLA_FLAGS": f"--xla_force_host_platform_device_count={_SHARDED_NUM_DEVICES}",
        },
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["num_devices"] == _SHARDED_NUM_DEVICES
    assert "batch" in report["gate_proj_spec"]
    assert report["max_abs_diff"] < 1e-2


@pytest.mark.manual
def test_real_gemma_matches_hf_reference():
    """Real Gemma 4 weights against HF reference features.

    `LTX_TEXT_ENCODER_DIR` holds the encoder in the HF pipeline layout; `LTX_TEXT_REFERENCE_DIR` holds
    `jax_reference.npz`, the features `scripts/encode_ltx25_text_features.py` computed for its prompts (right-padded,
    with the seeded synthetic 256-wide projection `proj256.npz` standing in for the 3 GB real one).
    """
    encoder_dir = os.environ["LTX_TEXT_ENCODER_DIR"]
    reference_dir = os.environ["LTX_TEXT_REFERENCE_DIR"]
    reference = np.load(f"{reference_dir}/jax_reference.npz", allow_pickle=True)
    config = _ltx_prompt_tokens.LtxTextEncoderConfig(
        encoder_path=encoder_dir, projection_path=f"{reference_dir}/proj256.npz"
    )
    encoder = _ltx_text_encoder.OnlineLtxTextEncoder(config, _single_device_mesh())
    prompts = [str(prompt) for prompt in reference["prompts"]]
    token_ids, token_mask = encoder.tokenizer.tokenize(prompts)
    np.testing.assert_array_equal(token_ids, reference["ids"])
    embeddings, _ = encoder.encode(token_ids, token_mask)
    embeddings = np.asarray(embeddings).astype(np.float32)
    expected_rows = reference["features"].view(ml_dtypes.bfloat16).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(reference["lengths"])])
    for row in range(len(prompts)):
        got = embeddings[row, : reference["lengths"][row]]
        expected = expected_rows[offsets[row] : offsets[row + 1]]
        relative = np.linalg.norm(got - expected) / np.linalg.norm(expected)
        assert relative < 0.05, (row, relative)


# The features of the prompt-variant store are bfloat16 outputs of the same encoder run on other hardware, so a feature
# may differ from the serving encoder's by rounding; the thresholds bound what rounding explains and are not calibrated
# against real weights.
_ENCODER_GATE_MAX_ABS_DIFF = 0.1
_ENCODER_GATE_MIN_COSINE = 0.999
_ENCODER_GATE_NUM_PROMPTS = 20
_ENCODER_GATE_NUM_SLOTS = 6


@pytest.mark.manual
def test_the_serving_encoder_reproduces_the_prompt_stores_features_for_a_prompt_packed_beside_others():
    """The sentence the experts read must encode, through the serving path (a buffer of several prompts, encoded on the
    serving mesh), to the features they trained on.

    `LTX_TEXT_ENCODER_DIR` and `LTX_TEXT_PROJECTION` are the serve host's copies of the Gemma encoder and the projection
    (the twin's `online_text_encoder`), and `LTX_PROMPT_STORE_DIR` the experts' prompt-variant store, which holds
    `prompt_variants.json` and the features of every variant. Run it on the TPU host that serves, where the weights
    are; it reads the store from its bucket.
    """
    config = _ltx_prompt_tokens.LtxTextEncoderConfig(
        encoder_path=os.environ["LTX_TEXT_ENCODER_DIR"], projection_path=os.environ["LTX_TEXT_PROJECTION"]
    )
    store_dir = os.environ["LTX_PROMPT_STORE_DIR"]
    store = _text_embedding_lookup.PromptTextEmbeddingLookup(store_dir)
    variants_by_prompt = json.loads(
        pathlib.Path(
            _download.maybe_download(_text_embedding_lookup.join_path(store_dir, "prompt_variants.json"))
        ).read_text()
    )
    keys = sorted(variants_by_prompt)
    stride = max(len(keys) // _ENCODER_GATE_NUM_PROMPTS, 1)
    sampled = [
        variants_by_prompt[key][index % len(variants_by_prompt[key])]
        for index, key in enumerate(keys[::stride][:_ENCODER_GATE_NUM_PROMPTS])
    ]
    assert len(sampled) == _ENCODER_GATE_NUM_PROMPTS

    encoder = _ltx_text_encoder.OnlineLtxTextEncoder(config, _ltx_text_encoder.serving_text_mesh(jax.devices()))
    tokenize = _ltx_prompt_tokens.TokenizeLatentPrompts(encoder.tokenizer, _ENCODER_GATE_NUM_SLOTS)
    for index, sentence in enumerate(sampled):
        stored = store.get_embedding_and_mask(sentence)
        assert stored is not None, f"{sentence!r} is not in the prompt store."
        stored_embedding, stored_mask = stored
        num_tokens = int(np.asarray(stored_mask).sum())
        assert encoder.tokenizer.count_tokens(sentence) == num_tokens, sentence

        steps = tuple(sampled[(index + offset) % len(sampled)] for offset in range(1, _ENCODER_GATE_NUM_SLOTS - 1))
        packed = tokenize({"prompt": sentence, "latent_prompts": steps})
        batch = {
            "text_token_ids": packed["text_token_ids"][np.newaxis],
            "latent_text_masks": packed["latent_text_masks"][np.newaxis],
        }
        embeddings = np.asarray(encoder.attach_packed_text_embeddings(batch)["text_embeddings"])[0]

        got = embeddings[:num_tokens].astype(np.float32)
        expected = np.asarray(stored_embedding)[:num_tokens].astype(np.float32)
        max_abs_diff = float(np.abs(got - expected).max())
        cosine = np.sum(got * expected, axis=-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(expected, axis=-1))
        assert max_abs_diff <= _ENCODER_GATE_MAX_ABS_DIFF, (sentence, max_abs_diff)
        assert float(cosine.min()) >= _ENCODER_GATE_MIN_COSINE, (sentence, float(cosine.min()))


# =============================================================================
# Serving: what a request's prompts came to, and encoding them outside the serving mesh
# =============================================================================


def _echo_of(tokenizer, episode_prompt: str, latent_prompts: tuple[str, ...], *, num_slots: int) -> dict:
    """The echo of a request whose schedule gave each latent of `latent_prompts` its prompt."""
    scheduled = {
        "prompt": episode_prompt,
        "latent_prompts": latent_prompts,
        _text_embedding_lookup.LATENT_PROMPT_PLAN_KEY: {
            "latent_prompts": list(latent_prompts),
            "schedule_windows": 2,
            "schedule_end_s": 4.0,
            "schedule_ends_early": False,
            "horizon_s": 3.0,
        },
    }
    tokenized = _ltx_prompt_tokens.TokenizeLatentPrompts(tokenizer, num_slots)(scheduled)
    echoed = _ltx_prompt_tokens.EchoLatentPromptSlots()(tokenized)
    assert _text_embedding_lookup.LATENT_PROMPT_PLAN_KEY not in echoed
    assert set(echoed) >= {"text_token_ids", "latent_text_slots", _text_embedding_lookup.LATENT_PROMPT_ECHO_KEY}
    return json.loads(echoed[_text_embedding_lookup.LATENT_PROMPT_ECHO_KEY])


def test_the_echo_names_the_prompt_every_latent_and_the_experts_read(tiny_encoder):
    echo = _echo_of(tiny_encoder.tokenizer, "w1 w2", ("w3", "w3", "w3", "w3", "w4", "w4", "w4"), num_slots=5)

    assert echo["episode_prompt"] == echo["experts_prompt"] == "w1 w2"
    assert echo["latent_prompts"] == ["w3", "w3", "w3", "w3", "w4", "w4", "w4"]
    assert echo["latent_slots"] == [1, 1, 1, 1, 2, 2, 2]
    assert echo["slot_prompts"] == ["w1 w2", "w3", "w4", "", ""]
    assert echo["latent_prompts_read"] == ["w3", "w3", "w3", "w3", "w4", "w4", "w4"]
    assert echo["overflow_latents"] == []
    assert echo["schedule_windows"] == 2
    assert echo["horizon_s"] == 3.0


def test_latents_that_read_the_episode_prompt_read_slot_zero(tiny_encoder):
    echo = _echo_of(
        tiny_encoder.tokenizer, "w1 w2", ("w1 w2", " w1  w2 ", "w1 w2", "w1 w2", "w3", "w3", "w3"), num_slots=5
    )

    assert echo["latent_slots"] == [0, 0, 0, 0, 1, 1, 1]
    assert echo["latent_prompts_read"][:4] == ["w1 w2"] * 4
    assert echo["overflow_latents"] == []


def test_latents_whose_prompts_find_no_text_rows_are_reported_and_logged_as_reading_the_previous_prompt(
    tiny_encoder, caplog
):
    # The episode prompt takes 3 of the 8 rows and each three-token step prompt 3 more: the third finds none.
    prompts = ("w3 w4", "w3 w4", "w3 w4", "w3 w4", "w5 w6", "w5 w6", "w5 w6")

    with caplog.at_level(logging.WARNING):
        echo = _echo_of(tiny_encoder.tokenizer, "w1 w2", prompts, num_slots=5)

    assert echo["latent_slots"] == [1] * 7
    assert echo["overflow_latents"] == [4, 5, 6]
    assert echo["latent_prompts"][4] == "w5 w6"
    assert echo["latent_prompts_read"] == ["w3 w4"] * 7
    assert sum("read the previous latent's prompt" in record.getMessage() for record in caplog.records) == 1


def test_a_sixth_distinct_prompt_finds_no_slot_and_is_reported_as_reading_the_previous_one(tmp_path, caplog):
    _write_tokenizer(tmp_path / "tokenizer")
    tokenizer = _ltx_prompt_tokens.PromptTokenizer(str(tmp_path / "tokenizer"), 64)

    with caplog.at_level(logging.WARNING):
        echo = _echo_of(tokenizer, "w1", ("w2", "w2", "w2", "w3", "w4", "w5", "w6"), num_slots=5)

    assert echo["latent_slots"] == [1, 1, 1, 2, 3, 4, 4]
    assert echo["slot_prompts"] == ["w1", "w2", "w3", "w4", "w5"]
    assert echo["overflow_latents"] == [6]
    assert echo["latent_prompts"][6] == "w6"
    assert echo["latent_prompts_read"][6] == "w5"
    assert any("[6]" in record.getMessage() for record in caplog.records)


def test_no_warning_is_logged_when_every_latent_gets_its_own_prompt(tiny_encoder, caplog):
    with caplog.at_level(logging.WARNING):
        _echo_of(tiny_encoder.tokenizer, "w1", ("w2", "w2", "w2", "w3", "w3", "w4", "w4"), num_slots=5)

    assert not [record for record in caplog.records if record.name == _ltx_text_encoder.logger.name]


def test_the_echo_checks_that_a_slot_was_chosen_for_every_planned_latent(tiny_encoder):
    tokenized = _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3)(
        {"prompt": "w1", "latent_prompts": ("w2", "w3")}
    )

    with pytest.raises(ValueError, match="3 latent prompts were planned but 2 slots chosen"):
        _ltx_prompt_tokens.EchoLatentPromptSlots()(
            {**tokenized, _text_embedding_lookup.LATENT_PROMPT_PLAN_KEY: {"latent_prompts": ["a", "b", "c"]}}
        )


def test_forbidding_overflow_changes_nothing_while_every_prompt_fits(tiny_encoder):
    request = {"prompt": "w1 w2", "latent_prompts": ("w3", "w3", "w1 w2", "w4")}

    allowed = _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3)(request)
    forbidden = _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3, forbid_overflow=True)(request)

    assert set(allowed) == set(forbidden)
    for key in allowed:
        np.testing.assert_array_equal(allowed[key], forbidden[key])


def test_a_prompt_that_finds_no_text_rows_is_an_error_when_overflow_is_forbidden(tiny_encoder):
    # The episode prompt takes 3 of the 8 rows and each three-token prompt 3 more: the second finds none.
    request = {"prompt": "w1 w2", "latent_prompts": ("w3 w4", "w5 w6")}

    _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3)(request)
    with pytest.raises(ValueError, match=r"'w5 w6' finds no free slot or text rows: 2 of 3 slots and 6 of 8 rows"):
        _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3, forbid_overflow=True)(request)


def test_a_prompt_that_finds_no_slot_is_an_error_when_overflow_is_forbidden(tmp_path):
    _write_tokenizer(tmp_path / "tokenizer")
    tokenizer = _ltx_prompt_tokens.PromptTokenizer(str(tmp_path / "tokenizer"), 64)
    request = {"prompt": "w1", "latent_prompts": ("w2", "w3", "w3", "w4")}

    allowed = _ltx_prompt_tokens.TokenizeLatentPrompts(tokenizer, 3)(request)
    with pytest.raises(ValueError, match=r"'w4' finds no free slot or text rows: 3 of 3 slots"):
        _ltx_prompt_tokens.TokenizeLatentPrompts(tokenizer, 3, forbid_overflow=True)(request)
    np.testing.assert_array_equal(allowed["latent_text_slots"], [1, 2, 2, 2])


def test_an_overflowing_first_latent_would_read_slot_zero_unless_overflow_is_forbidden(tiny_encoder):
    request = {"prompt": "w1 w2 w3 w4", "latent_prompts": ("w5 w6 w7",)}

    allowed = _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3)(request)

    np.testing.assert_array_equal(allowed["latent_text_slots"], [0])
    with pytest.raises(ValueError, match="finds no free slot or text rows"):
        _ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3, forbid_overflow=True)(request)


def test_the_serving_mesh_gives_every_device_to_the_tensor_axis():
    mesh = _ltx_text_encoder.serving_text_mesh(jax.devices()[:1])

    assert mesh.axis_names == (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS, _sharding.TENSOR_AXIS)
    assert dict(mesh.shape) == {_sharding.BATCH_AXIS: 1, _sharding.FSDP_AXIS: 1, _sharding.TENSOR_AXIS: 1}


def test_the_serving_prompt_encoder_gives_the_features_the_training_encoder_does(tmp_path):
    config = _write_encoder(tmp_path)
    training_encoder = _ltx_text_encoder.OnlineLtxTextEncoder(config, _single_device_mesh())
    sample = _ltx_prompt_tokens.TokenizeLatentPrompts(training_encoder.tokenizer, 3)(
        {"prompt": "w1 w2", "latent_prompts": ("w3", "w3", "w4")}
    )
    batch = {
        _text_embedding_lookup.TEXT_TOKEN_IDS_KEY: sample[_text_embedding_lookup.TEXT_TOKEN_IDS_KEY][None],
        _text_embedding_lookup.LATENT_TEXT_MASKS_KEY: sample[_text_embedding_lookup.LATENT_TEXT_MASKS_KEY][None],
    }

    encode = _policy_config.build_prompt_token_encoder(config, jax.devices()[:1], num_latent_text_slots=3)
    served = encode(dict(batch))
    trained = training_encoder.attach_packed_text_embeddings(dict(batch))

    assert _text_embedding_lookup.TEXT_TOKEN_IDS_KEY not in served
    assert served[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY].shape == (1, _MAX_TOKENS, _OUT_DIM)
    np.testing.assert_allclose(
        np.asarray(served[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY]).astype(np.float32),
        np.asarray(trained[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY]).astype(np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_the_serving_encoder_warms_up_at_the_shapes_of_a_request(tmp_path, monkeypatch):
    config = _write_encoder(tmp_path)
    shapes = []

    def recording_attach(self, batch):
        del self
        shapes.append(
            {
                key: np.asarray(batch[key]).shape
                for key in (_text_embedding_lookup.TEXT_TOKEN_IDS_KEY, "latent_text_masks")
            }
        )
        return {}

    monkeypatch.setattr(_ltx_text_encoder.OnlineLtxTextEncoder, "attach_packed_text_embeddings", recording_attach)

    _policy_config.build_prompt_token_encoder(config, jax.devices()[:1], num_latent_text_slots=5)

    assert shapes == [{"text_token_ids": (1, _MAX_TOKENS), "latent_text_masks": (1, 5, _MAX_TOKENS)}]


def _chain(*transforms) -> types.SimpleNamespace:
    return types.SimpleNamespace(data_transforms=types.SimpleNamespace(inputs=list(transforms)))


def test_an_encoder_is_built_only_for_a_chain_that_leaves_packed_tokens(tmp_path, monkeypatch, tiny_encoder):
    config = _write_encoder(tmp_path)
    tokenizing = _chain(_ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3))
    serving_config = types.SimpleNamespace(name="twin", data=types.SimpleNamespace(online_text_encoder=config))
    built = []
    monkeypatch.setattr(
        _policy_config,
        "build_prompt_token_encoder",
        lambda *args, **kwargs: built.append((args, kwargs)) or "encoder",
    )
    devices = jax.devices()[:1]

    # The factory names an encoder, as a training config's does, but a chain that packs no tokens needs none.
    assert (
        _policy_config.prompt_token_encoder_for_serving(serving_config, _chain(), devices, num_latent_text_slots=3)
        is None
    )
    assert not built
    assert (
        _policy_config.prompt_token_encoder_for_serving(serving_config, tokenizing, devices, num_latent_text_slots=3)
        == "encoder"
    )
    assert built == [((config, devices), {"num_latent_text_slots": 3})]


def test_a_chain_that_packs_tokens_needs_an_encoder_and_a_model_that_reads_per_latent_prompts(tiny_encoder):
    tokenizing = _chain(_ltx_prompt_tokens.TokenizeLatentPrompts(tiny_encoder.tokenizer, 3))
    devices = jax.devices()[:1]
    without_encoder = types.SimpleNamespace(name="twin", data=types.SimpleNamespace())
    with_encoder = types.SimpleNamespace(name="twin", data=types.SimpleNamespace(online_text_encoder=object()))

    with pytest.raises(ValueError, match="names no online_text_encoder"):
        _policy_config.prompt_token_encoder_for_serving(without_encoder, tokenizing, devices, num_latent_text_slots=3)
    with pytest.raises(ValueError, match="model that reads one prompt"):
        _policy_config.prompt_token_encoder_for_serving(with_encoder, tokenizing, devices, num_latent_text_slots=None)


def test_a_tokenizers_digest_is_the_sha256_of_its_file(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    _write_tokenizer(first)
    second.mkdir()
    (second / "tokenizer.json").write_text("{}")

    digest = _ltx_prompt_tokens.PromptTokenizer(str(first), _MAX_TOKENS).file_sha256()

    assert digest == hashlib.sha256((first / "tokenizer.json").read_bytes()).hexdigest()
    assert _ltx_prompt_tokens.PromptTokenizer(str(second), _MAX_TOKENS).file_sha256() != digest


def _twin_with_metadata(policy_metadata, online_text_encoder=None) -> types.SimpleNamespace:
    data = (
        types.SimpleNamespace()
        if online_text_encoder is None
        else types.SimpleNamespace(online_text_encoder=online_text_encoder)
    )
    return types.SimpleNamespace(name="twin", policy_metadata=policy_metadata, data=data)


def test_a_server_that_builds_prompts_from_a_schedule_publishes_the_digest_of_its_tokenizer(tmp_path):
    _write_tokenizer(tmp_path / "tokenizer")
    config = _ltx_prompt_tokens.LtxTextEncoderConfig(
        encoder_path=str(tmp_path), projection_path=str(tmp_path / "text_projection.npz"), max_tokens=_MAX_TOKENS
    )
    twin = _twin_with_metadata({"prompt_schedule_protocol": {"key": "prompt_schedule"}, "text_seq_len": 8}, config)

    metadata = _policy_config.serving_policy_metadata(twin)

    expected_digest = hashlib.sha256((tmp_path / "tokenizer" / "tokenizer.json").read_bytes()).hexdigest()
    assert metadata == {
        **twin.policy_metadata,
        _ltx_prompt_tokens.PROMPT_TOKENIZER_SHA256_METADATA_KEY: expected_digest,
    }
    assert _ltx_prompt_tokens.PROMPT_TOKENIZER_SHA256_METADATA_KEY not in twin.policy_metadata


def test_metadata_that_names_no_schedule_protocol_is_published_as_the_config_states_it():
    assert _policy_config.serving_policy_metadata(_twin_with_metadata({"text_seq_len": 8})) == {"text_seq_len": 8}
    assert _policy_config.serving_policy_metadata(_twin_with_metadata(None)) is None


def test_a_schedule_protocol_needs_an_encoder_whose_tokenizer_the_metadata_can_name():
    twin = _twin_with_metadata({"prompt_schedule_protocol": {"key": "prompt_schedule"}})

    with pytest.raises(ValueError, match="no online_text_encoder"):
        _policy_config.serving_policy_metadata(twin)
