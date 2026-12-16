"""A tiny Gemma-style text encoder written to disk, for the tests that load or serve one."""

import json
import math
import pathlib

import ml_dtypes
import numpy as np
import numpy.typing as npt
import tokenizers
from tokenizers import models
from tokenizers import pre_tokenizers
from tokenizers import processors

from optimist.video_prediction import ltx_text_encoder as _ltx_text_encoder
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens

VOCAB = ["<pad>", "<eos>", "<bos>", "[UNK]", *[f"w{index}" for index in range(46)]]
HIDDEN = 32
NUM_LAYERS = 4
OUT_DIM = 12
MAX_TOKENS = 8
TEXT_CONFIG = {
    "vocab_size": len(VOCAB),
    "hidden_size": HIDDEN,
    "intermediate_size": 64,
    "num_hidden_layers": NUM_LAYERS,
    "layer_types": ["sliding_attention", "full_attention"] * (NUM_LAYERS // 2),
    "num_attention_heads": 4,
    "head_dim": 8,
    "num_key_value_heads": 2,
    "global_head_dim": 16,
    "num_global_key_value_heads": 1,
    "attention_k_eq_v": True,
    "attention_bias": False,
    "hidden_activation": "gelu_pytorch_tanh",
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "enable_moe_block": False,
    "use_double_wide_mlp": False,
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    "sliding_window": 64,
    "rms_norm_eps": 1e-6,
}
SAFETENSORS_DTYPE_NAMES = {np.dtype(np.float32): "F32", np.dtype(ml_dtypes.bfloat16): "BF16"}


def write_safetensors(path: pathlib.Path, tensors: dict[str, np.ndarray]) -> None:
    """Writes float32 or bfloat16 `tensors` to `path` in the safetensors format."""
    header, chunks, offset = {}, [], 0
    for name, array in tensors.items():
        data = np.ascontiguousarray(array).tobytes()
        header[name] = {
            "dtype": SAFETENSORS_DTYPE_NAMES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    header_bytes = json.dumps(header).encode()
    path.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes + b"".join(chunks))


def random_weights(seed: int) -> dict[str, np.ndarray]:
    """Random float32 weights, drawn from `seed`, for every tensor of the tiny encoder under its checkpoint name."""
    rng = np.random.default_rng(seed)
    spec = _ltx_text_encoder.GemmaTextSpec.from_text_config(TEXT_CONFIG)

    def normal(*shape: int, scale: float) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    prefix = "model.language_model."
    weights = {
        f"{prefix}embed_tokens.weight": normal(len(VOCAB), HIDDEN, scale=0.5),
        f"{prefix}norm.weight": 1.0 + normal(HIDDEN, scale=0.1),
    }
    for layer in range(NUM_LAYERS):
        full = TEXT_CONFIG["layer_types"][layer] == "full_attention"
        for name, shape in _ltx_text_encoder.layer_tensor_shapes(spec, full=full).items():
            is_scale = len(shape) == 1
            value = 1.0 + normal(*shape, scale=0.1) if is_scale else normal(*shape, scale=1.0 / math.sqrt(shape[-1]))
            weights[_ltx_text_encoder.checkpoint_tensor_name(layer, name)] = value
    return weights


def write_tokenizer(directory: pathlib.Path) -> None:
    """Creates `directory` and writes into it a `tokenizer.json` that splits on whitespace over `VOCAB` and prepends
    `<bos>`."""
    tokenizer = tokenizers.Tokenizer(
        models.WordLevel({token: index for index, token in enumerate(VOCAB)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 2)])
    directory.mkdir(parents=True)
    tokenizer.save(str(directory / "tokenizer.json"))


def write_encoder(
    root: pathlib.Path, *, seed: int = 0, dtype: npt.DTypeLike = np.float32
) -> _ltx_prompt_tokens.LtxTextEncoderConfig:
    """Writes a tiny encoder under `root`: sharded weights stored as `dtype`, a tokenizer and a text projection.

    Returns the config that loads it, with `max_tokens=MAX_TOKENS` and float32 compute.
    """
    weights = random_weights(seed)
    encoder_dir = root / "text_encoder"
    encoder_dir.mkdir(parents=True)
    (encoder_dir / "config.json").write_text(json.dumps({"text_config": TEXT_CONFIG}))
    names = sorted(weights)
    half = len(names) // 2
    shards = {"model-00001.safetensors": names[:half], "model-00002.safetensors": names[half:]}
    for file_name, shard_names in shards.items():
        write_safetensors(encoder_dir / file_name, {name: weights[name].astype(dtype) for name in shard_names})
    weight_map = {name: file_name for file_name, shard_names in shards.items() for name in shard_names}
    (encoder_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    write_tokenizer(root / "tokenizer")
    rng = np.random.default_rng(seed + 1)
    num_rows = HIDDEN * (NUM_LAYERS + 1)
    np.savez(
        root / "text_projection.npz",
        kernel=(rng.standard_normal((num_rows, OUT_DIM)) / math.sqrt(num_rows)).astype(np.float32),
        bias=rng.standard_normal(OUT_DIM).astype(np.float32),
    )
    return _ltx_prompt_tokens.LtxTextEncoderConfig(
        encoder_path=str(root),
        projection_path=str(root / "text_projection.npz"),
        max_tokens=MAX_TOKENS,
        dtype="float32",
    )
