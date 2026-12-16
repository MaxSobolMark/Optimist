"""Online LTX-2.5 text features: Gemma 4 and the connector's `video_text_proj_in` in JAX, on the training mesh.

The LTX-2.5 video connector reads, for every prompt token, the hidden states of all Gemma 4 layers (the embedding
output, each decoder layer's output, the last one after the final norm), each RMS-normalized over the width,
concatenated width-major, rescaled by `sqrt(out_dim / width)` and projected by `text_projection.npz`. This module
computes exactly those features, as `scripts/encode_ltx25_text_features.py` does with the HF model, so a run can
encode its prompts on the accelerator instead of reading a precomputed store:

* `ltx_prompt_tokens` holds the encoder's settings and the host-side tokenizer that packs a sample's prompts into one
  token buffer (`TokenizeLatentPrompts`).
* `OnlineLtxTextEncoder.encode` maps token ids to `text_embeddings` `[b, max_tokens, out_dim]` (bfloat16, zero past
  each prompt, as `PromptTextEmbeddingLookup` returns them) and `text_embeddings_mask`;
  `attach_packed_text_embeddings` encodes a packed buffer, each prompt attending only to itself with its own
  positions, so every prompt's rows equal its features encoded alone and a sample costs one sequence however many
  prompts it packs. The Gemma weights and projection are sharded over every device of the mesh (24 GB of bf16
  weights do not fit one v5e chip). For training batches, each layer's weights are gathered only while that layer
  runs; serving's single request row instead runs tensor-parallel (`tensor_parallel=True`): each device keeps its
  heads and MLP columns and only the activations move, since gathering 20 GB of weights per request took ~0.26 s on a
  v4 host whose compute for the row takes milliseconds.

Padding a prompt to `max_tokens` (128) on the right instead of the pipeline's 1024 on the left leaves its tokens'
features unchanged up to bf16 noise: padding is masked and RoPE is relative. `max_tokens` may not exceed Gemma's
1024-token sliding window, which then covers the whole sequence, so the sliding-window layers attend like the
full-attention ones and differ from them only in their projections and RoPE.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import json
import logging
import math
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from optimist.training import sharding as _sharding
from optimist_core import array_typing as at
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import text_embedding_lookup as _text_embedding_lookup
import optimist_core.download as _download

logger = logging.getLogger(__name__)

# `LTX2AudioVideoGemmaTextEncoder`'s per-layer feature norm epsilon.
_FEATURE_NORM_EPS = 1e-6
_TEXT_ENCODER_SUBDIR = "text_encoder"
# Smaller weights (norm scales) are replicated rather than sharded.
_MIN_SHARDED_BYTES = 2**20
_LANGUAGE_MODEL_PREFIX = "model.language_model."
_PROJECTION_PRECISIONS = {
    "default": jax.lax.Precision.DEFAULT,
    "high": jax.lax.Precision.HIGH,
    "highest": jax.lax.Precision.HIGHEST,
}


# =============================================================================
# Gemma 4 text model spec and weights
# =============================================================================


@dataclasses.dataclass(frozen=True)
class GemmaTextSpec:
    """The parts of a Gemma 4 text config the feature forward depends on.

    Layers repeat in groups of `group_size`: `group_size - 1` sliding-window layers, then one full-attention
    layer, whose keys double as its values (`attention_k_eq_v`) and whose RoPE rotates a fraction of each head.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    group_size: int
    num_heads: int
    sliding_head_dim: int
    sliding_num_kv_heads: int
    sliding_rope_theta: float
    full_head_dim: int
    full_num_kv_heads: int
    full_rope_theta: float
    full_partial_rotary_factor: float
    sliding_window: int
    rms_norm_eps: float

    @property
    def num_groups(self) -> int:
        return self.num_layers // self.group_size

    @property
    def num_feature_states(self) -> int:
        """Hidden states per token that the projection reads: the embedding output and every layer's output."""
        return self.num_layers + 1

    @classmethod
    def from_text_config(cls, text_config: Mapping[str, Any]) -> "GemmaTextSpec":
        """Validate that the forward here covers `text_config` and extract its spec."""
        required_values = {
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "use_double_wide_mlp": False,
            "attention_bias": False,
            "attention_k_eq_v": True,
            "hidden_activation": "gelu_pytorch_tanh",
        }
        for key, expected in required_values.items():
            if text_config.get(key, expected) != expected:
                raise ValueError(f"Gemma text config has {key}={text_config[key]!r}; only {expected!r} is ported.")
        layer_types = list(text_config["layer_types"])
        num_layers = int(text_config["num_hidden_layers"])
        if len(layer_types) != num_layers:
            raise ValueError(f"{len(layer_types)} layer types for {num_layers} layers.")
        group_size = layer_types.index("full_attention") + 1
        expected_types = (["sliding_attention"] * (group_size - 1) + ["full_attention"]) * (num_layers // group_size)
        if group_size < 2 or layer_types != expected_types:
            raise ValueError(
                f"Expected layers in groups of sliding layers ending in one full layer, got {layer_types}."
            )
        rope = text_config["rope_parameters"]
        if rope["sliding_attention"]["rope_type"] != "default" or rope["full_attention"]["rope_type"] != "proportional":
            raise ValueError(f"Unsupported RoPE parameters {rope}.")
        return cls(
            vocab_size=int(text_config["vocab_size"]),
            hidden_size=int(text_config["hidden_size"]),
            intermediate_size=int(text_config["intermediate_size"]),
            num_layers=num_layers,
            group_size=group_size,
            num_heads=int(text_config["num_attention_heads"]),
            sliding_head_dim=int(text_config["head_dim"]),
            sliding_num_kv_heads=int(text_config["num_key_value_heads"]),
            sliding_rope_theta=float(rope["sliding_attention"]["rope_theta"]),
            full_head_dim=int(text_config["global_head_dim"]),
            full_num_kv_heads=int(text_config["num_global_key_value_heads"]),
            full_rope_theta=float(rope["full_attention"]["rope_theta"]),
            full_partial_rotary_factor=float(rope["full_attention"].get("partial_rotary_factor", 1.0)),
            sliding_window=int(text_config["sliding_window"]),
            rms_norm_eps=float(text_config["rms_norm_eps"]),
        )


_NORM_NAMES = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
_SAFETENSORS_DTYPES = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "F16": np.float16}


class _SafetensorsReader:
    """Memory-mapped reads of slices of the tensors of an HF safetensors checkpoint directory."""

    def __init__(self, directory: pathlib.Path) -> None:
        index_path = directory / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            weight_map = dict.fromkeys(self._read_header(directory / "model.safetensors")[0], "model.safetensors")
            weight_map.pop("__metadata__", None)
        self._file_of = {name: directory / file_name for name, file_name in weight_map.items()}
        self._headers: dict[pathlib.Path, tuple[dict[str, Any], int]] = {}

    @staticmethod
    def _read_header(path: pathlib.Path) -> tuple[dict[str, Any], int]:
        with open(path, "rb") as file:
            header_size = int.from_bytes(file.read(8), "little")
            return json.loads(file.read(header_size)), 8 + header_size

    def array(self, name: str) -> np.ndarray:
        """A read-only memory map of tensor `name`."""
        path = self._file_of[name]
        if path not in self._headers:
            self._headers[path] = self._read_header(path)
        header, data_start = self._headers[path]
        entry = header[name]
        dtype = np.dtype(_SAFETENSORS_DTYPES[entry["dtype"]])
        begin, _ = entry["data_offsets"]
        return np.memmap(path, dtype=dtype, mode="r", offset=data_start + begin, shape=tuple(entry["shape"]))


def layer_tensor_shapes(spec: GemmaTextSpec, *, full: bool) -> dict[str, tuple[int, ...]]:
    """Per-layer tensor shapes in the checkpoint's `[out, in]` layout."""
    head_dim = spec.full_head_dim if full else spec.sliding_head_dim
    num_kv_heads = spec.full_num_kv_heads if full else spec.sliding_num_kv_heads
    shapes = {
        **dict.fromkeys(_NORM_NAMES, (spec.hidden_size,)),
        "layer_scalar": (1,),
        "q_norm": (head_dim,),
        "k_norm": (head_dim,),
        "q_proj": (spec.num_heads * head_dim, spec.hidden_size),
        "k_proj": (num_kv_heads * head_dim, spec.hidden_size),
        "o_proj": (spec.hidden_size, spec.num_heads * head_dim),
        "gate_proj": (spec.intermediate_size, spec.hidden_size),
        "up_proj": (spec.intermediate_size, spec.hidden_size),
        "down_proj": (spec.hidden_size, spec.intermediate_size),
    }
    if not full:
        shapes["v_proj"] = (num_kv_heads * head_dim, spec.hidden_size)
    return shapes


def checkpoint_tensor_name(layer: int, name: str) -> str:
    """The safetensors name of decoder layer `layer`'s tensor `name` (a key of `layer_tensor_shapes`)."""
    if name in _NORM_NAMES or name == "layer_scalar":
        module = ""
    elif name in ("gate_proj", "up_proj", "down_proj"):
        module = "mlp."
    else:
        module = "self_attn."
    suffix = "" if name == "layer_scalar" else ".weight"
    return f"{_LANGUAGE_MODEL_PREFIX}layers.{layer}.{module}{name}{suffix}"


def _weight_sharding(
    shape: tuple[int, ...],
    dtype: np.dtype,
    mesh: jax.sharding.Mesh,
    *,
    num_stacked_dims: int,
    preferred_axis: int | None = None,
) -> jax.sharding.NamedSharding:
    """Shard `preferred_axis`, else the largest non-stacked dimension, that divides over every device of the mesh.

    Weights under `_MIN_SHARDED_BYTES` are replicated. A larger weight with no dimension that divides is an error,
    since replicating it on every chip would exhaust memory far from its cause.
    """
    num_devices = mesh.devices.size
    if num_devices == 1 or math.prod(shape) * np.dtype(dtype).itemsize < _MIN_SHARDED_BYTES:
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    candidates = [axis for axis in range(num_stacked_dims, len(shape)) if shape[axis] % num_devices == 0]
    if not candidates:
        raise ValueError(
            f"No dimension of a {shape} text encoder weight (past the {num_stacked_dims} stacked ones) divides over "
            f"the mesh's {num_devices} devices."
        )
    axis = preferred_axis if preferred_axis in candidates else max(candidates, key=lambda candidate: shape[candidate])
    partition = [None] * len(shape)
    partition[axis] = tuple(mesh.axis_names)
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*partition))


# Tensor-parallel layout of a decoder layer's projections (`[out, in]`): the ones that make heads or MLP columns shard
# their outputs, the ones that read them shard their inputs, so each device computes its own heads and columns and the
# layer's output is one sum over devices.
_TENSOR_PARALLEL_OUTPUT_SHARDED = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
_TENSOR_PARALLEL_INPUT_SHARDED = ("o_proj", "down_proj")


def _tensor_parallel_sharding(
    name: str,
    shape: tuple[int, ...],
    spec: GemmaTextSpec,
    mesh: jax.sharding.Mesh,
    *,
    full: bool,
    num_stacked_dims: int,
) -> jax.sharding.NamedSharding:
    """Where decoder layer tensor `name` (stacked `shape`) lives in the tensor-parallel layout.

    Heads split whole over the devices; key and value projections whose heads do not divide (the full-attention
    layers' single shared head) are replicated, which is small, and every device reads them for its own query heads.
    """
    num_devices = mesh.devices.size
    num_kv_heads = spec.full_num_kv_heads if full else spec.sliding_num_kv_heads
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    if name in _TENSOR_PARALLEL_OUTPUT_SHARDED:
        axis = num_stacked_dims
    elif name in _TENSOR_PARALLEL_INPUT_SHARDED:
        axis = num_stacked_dims + 1
    else:
        return replicated
    if name in ("k_proj", "v_proj") and num_kv_heads % num_devices:
        return replicated
    if (name in ("q_proj", "o_proj") and spec.num_heads % num_devices) or shape[axis] % num_devices:
        raise ValueError(f"Decoder tensor {name} {shape} does not split whole heads over {num_devices} devices.")
    partition = [None] * len(shape)
    partition[axis] = tuple(mesh.axis_names)
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*partition))


def _make_global_array(
    shape: tuple[int, ...],
    dtype: np.dtype,
    mesh: jax.sharding.Mesh,
    read: Callable[[tuple[slice, ...]], np.ndarray],
    *,
    num_stacked_dims: int = 0,
    preferred_axis: int | None = None,
    sharding: jax.sharding.NamedSharding | None = None,
) -> jax.Array:
    """A mesh-sharded array whose shards each process reads (only its own) with `read(index)`: by `sharding`, else by
    `_weight_sharding`."""
    if sharding is None:
        sharding = _weight_sharding(
            shape, dtype, mesh, num_stacked_dims=num_stacked_dims, preferred_axis=preferred_axis
        )

    def read_shard(index: tuple[slice, ...]) -> np.ndarray:
        full_index = tuple(index) + (slice(None),) * (len(shape) - len(index))
        return np.ascontiguousarray(read(full_index), dtype=dtype)

    return jax.make_array_from_callback(shape, sharding, read_shard)


def load_text_encoder_params(
    config: _ltx_prompt_tokens.LtxTextEncoderConfig, mesh: jax.sharding.Mesh, *, tensor_parallel: bool = False
) -> tuple[GemmaTextSpec, dict[str, Any]]:
    """Read the Gemma 4 text weights and the projection onto `mesh`, each process reading only its own shards.

    Layer weights are stacked as `[groups, group_size - 1, ...]` (sliding layers) and `[groups, ...]` (full
    layers) in the checkpoint's `[out, in]` layout; the projection kernel is split into the embedding output's
    rows `[width, out_dim]` and every layer output's rows `[groups, group_size, width, out_dim]`. With
    `tensor_parallel`, layer weights take the tensor-parallel layout (`_tensor_parallel_sharding`) and the projection
    shards its output columns, for `text_features(..., tensor_parallel=True)`.
    """
    encoder_dir = _download.maybe_download(_text_embedding_lookup.join_path(config.encoder_path, _TEXT_ENCODER_SUBDIR))
    text_config = json.loads((encoder_dir / "config.json").read_text())
    spec = GemmaTextSpec.from_text_config(text_config.get("text_config", text_config))
    if config.max_tokens > spec.sliding_window:
        raise ValueError(f"max_tokens {config.max_tokens} exceeds the sliding window {spec.sliding_window}.")
    reader = _SafetensorsReader(encoder_dir)
    dtype = np.dtype(jnp.dtype(config.dtype))

    def stacked_layers(*, full: bool) -> dict[str, jax.Array]:
        layers_per_group = 1 if full else spec.group_size - 1
        stacked = {}
        for name, layer_shape in layer_tensor_shapes(spec, full=full).items():

            def read(index: tuple[slice, ...], name: str = name) -> np.ndarray:
                groups = range(spec.num_groups)[index[0]]
                if full:
                    rest = index[1:]
                    return np.stack(
                        [
                            reader.array(checkpoint_tensor_name(group * spec.group_size + spec.group_size - 1, name))[
                                rest
                            ]
                            for group in groups
                        ]
                    )
                offsets = range(layers_per_group)[index[1]]
                rest = index[2:]
                return np.stack(
                    [
                        np.stack(
                            [
                                reader.array(checkpoint_tensor_name(group * spec.group_size + offset, name))[rest]
                                for offset in offsets
                            ]
                        )
                        for group in groups
                    ]
                )

            stacked_shape = (spec.num_groups, *(() if full else (layers_per_group,)), *layer_shape)
            num_stacked_dims = 1 if full else 2
            sharding = None
            if tensor_parallel:
                sharding = _tensor_parallel_sharding(
                    name, stacked_shape, spec, mesh, full=full, num_stacked_dims=num_stacked_dims
                )
            stacked[name] = _make_global_array(
                stacked_shape, dtype, mesh, read, num_stacked_dims=num_stacked_dims, sharding=sharding
            )
        return stacked

    embed_name = f"{_LANGUAGE_MODEL_PREFIX}embed_tokens.weight"
    final_norm_name = f"{_LANGUAGE_MODEL_PREFIX}norm.weight"
    embed_shape = (spec.vocab_size, spec.hidden_size)
    params: dict[str, Any] = {
        # Sharded over the width rather than the vocabulary, so the token lookup needs no gather of the table.
        "embed": _make_global_array(
            embed_shape, dtype, mesh, lambda index: reader.array(embed_name)[index], preferred_axis=1
        ),
        "final_norm": _make_global_array(
            (spec.hidden_size,), dtype, mesh, lambda index: reader.array(final_norm_name)[index]
        ),
        "sliding": stacked_layers(full=False),
        "full": stacked_layers(full=True),
    }
    params.update(
        _load_projection(
            config.projection_path,
            spec,
            mesh,
            np.dtype(jnp.dtype(config.projection_dtype)),
            shard_output_columns=tensor_parallel,
        )
    )
    return spec, params


def _load_projection(
    projection_path: str,
    spec: GemmaTextSpec,
    mesh: jax.sharding.Mesh,
    kernel_dtype: np.dtype,
    *,
    shard_output_columns: bool = False,
) -> dict[str, jax.Array]:
    with np.load(_download.maybe_download(projection_path)) as projection:
        kernel = np.asarray(projection["kernel"], dtype=np.float32)
        bias = np.asarray(projection["bias"], dtype=np.float32)
    width, num_states = spec.hidden_size, spec.num_feature_states
    if kernel.shape[0] != width * num_states or bias.shape != (kernel.shape[1],):
        raise ValueError(
            f"Projection kernel {kernel.shape} / bias {bias.shape} does not read {num_states} states of width {width}."
        )
    out_dim = kernel.shape[1]
    # The reference flattens `[tokens, width, states]` features, so kernel row `w * states + s` reads width
    # channel `w` of hidden state `s`.
    kernel_by_state = kernel.reshape(width, num_states, out_dim)

    def read_layers(index: tuple[slice, ...]) -> np.ndarray:
        groups = range(spec.num_groups)[index[0]]
        offsets = range(spec.group_size)[index[1]]
        states = [1 + group * spec.group_size + offset for group in groups for offset in offsets]
        rows = kernel_by_state[index[2], :, index[3]][:, states]
        return rows.transpose(1, 0, 2).reshape(len(groups), len(offsets), rows.shape[0], rows.shape[2])

    # With `shard_output_columns`, each device accumulates its own columns of the features (where they divide over the
    # mesh; otherwise the largest dimension that divides is sharded).
    return {
        "projection_embed": _make_global_array(
            (width, out_dim),
            kernel_dtype,
            mesh,
            lambda index: kernel_by_state[index[0], 0, index[1]],
            preferred_axis=1 if shard_output_columns else None,
        ),
        "projection_layers": _make_global_array(
            (spec.num_groups, spec.group_size, width, out_dim),
            kernel_dtype,
            mesh,
            read_layers,
            num_stacked_dims=2,
            preferred_axis=3 if shard_output_columns else None,
        ),
        "projection_bias": jax.device_put(bias, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())),
    }


# =============================================================================
# Forward
# =============================================================================


def _rms_norm(x: jax.Array, weight: jax.Array | None, eps: float) -> jax.Array:
    """Gemma 4's RMS norm: float32 statistics, a plain (not `1 + w`) scale, the input's dtype out."""
    x32 = x.astype(jnp.float32)
    normalized = x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + eps)
    if weight is not None:
        normalized = normalized * weight.astype(jnp.float32)
    return normalized.astype(x.dtype)


def _rope_tables(spec: GemmaTextSpec, num_tokens: int, dtype: jnp.dtype, *, full: bool) -> tuple[jax.Array, jax.Array]:
    """`cos`, `sin` `[t, head_dim]` for positions `0..t-1`, as the HF rotary embedding builds them."""
    if full:
        head_dim, theta = spec.full_head_dim, spec.full_rope_theta
        # Proportional RoPE rotates the first `partial_rotary_factor` of the frequencies and leaves the rest fixed.
        num_rotated = int(spec.full_partial_rotary_factor * head_dim // 2)
        exponents = np.arange(0, 2 * num_rotated, 2, dtype=np.float32) / np.float32(head_dim)
        inv_freq = np.concatenate(
            [1.0 / np.float32(theta) ** exponents, np.zeros(head_dim // 2 - num_rotated, dtype=np.float32)]
        )
    else:
        head_dim, theta = spec.sliding_head_dim, spec.sliding_rope_theta
        exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
        inv_freq = 1.0 / np.float32(theta) ** exponents
    freqs = np.arange(num_tokens, dtype=np.float32)[:, None] * inv_freq.astype(np.float32)[None, :]
    angles = jnp.asarray(np.concatenate([freqs, freqs], axis=-1))
    return jnp.cos(angles).astype(dtype), jnp.sin(angles).astype(dtype)


def _apply_rope(
    x: at.Float[at.Array, "b t heads head_dim"],
    cos: at.Float[at.Array, "b t head_dim"],
    sin: at.Float[at.Array, "b t head_dim"],
) -> at.Float[at.Array, "b t heads head_dim"]:
    """Rotate every head of `x` by the per-token tables `cos`, `sin`."""
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, :, None, :] + rotated * sin[:, :, None, :]


def _attention(
    x: at.Float[at.Array, "b t h"],
    layer: Mapping[str, jax.Array],
    spec: GemmaTextSpec,
    rope: tuple[jax.Array, jax.Array],
    allowed: at.Bool[at.Array, "b t t"],
    *,
    full: bool,
) -> at.Float[at.Array, "b t h"]:
    """Gemma 4 self-attention, in which query token `t` attends to key token `s` where `allowed[:, t, s]`."""
    batch_size, num_tokens, _ = x.shape
    head_dim = spec.full_head_dim if full else spec.sliding_head_dim
    num_kv_heads = spec.full_num_kv_heads if full else spec.sliding_num_kv_heads
    queries_per_kv_head = spec.num_heads // num_kv_heads
    cos, sin = rope

    query = jnp.einsum("bth,oh->bto", x, layer["q_proj"]).reshape(batch_size, num_tokens, spec.num_heads, head_dim)
    query = _apply_rope(_rms_norm(query, layer["q_norm"], spec.rms_norm_eps), cos, sin)
    key = jnp.einsum("bth,oh->bto", x, layer["k_proj"]).reshape(batch_size, num_tokens, num_kv_heads, head_dim)
    # Full-attention layers have no value projection: their values are the raw keys (`attention_k_eq_v`).
    value = key if full else jnp.einsum("bth,oh->bto", x, layer["v_proj"]).reshape(key.shape)
    key = _apply_rope(_rms_norm(key, layer["k_norm"], spec.rms_norm_eps), cos, sin)
    value = _rms_norm(value, None, spec.rms_norm_eps)

    # Gemma 4 normalizes queries and keys instead of scaling the logits.
    query = query.reshape(batch_size, num_tokens, num_kv_heads, queries_per_kv_head, head_dim)
    logits = jnp.einsum("btkgd,bskd->bkgts", query, key, preferred_element_type=jnp.float32)
    logits = jnp.where(allowed[:, None, None], logits, jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(logits, axis=-1).astype(x.dtype)
    attended = jnp.einsum("bkgts,bskd->btkgd", probs, value)
    attended = attended.reshape(batch_size, num_tokens, spec.num_heads * head_dim)
    return jnp.einsum("bti,oi->bto", attended, layer["o_proj"])


def _decoder_layer(
    hidden: at.Float[at.Array, "b t h"],
    layer: Mapping[str, jax.Array],
    spec: GemmaTextSpec,
    rope: tuple[jax.Array, jax.Array],
    allowed: at.Bool[at.Array, "b t t"],
    *,
    full: bool,
) -> at.Float[at.Array, "b t h"]:
    eps = spec.rms_norm_eps
    attended = _attention(_rms_norm(hidden, layer["input_layernorm"], eps), layer, spec, rope, allowed, full=full)
    hidden = hidden + _rms_norm(attended, layer["post_attention_layernorm"], eps)
    mlp_input = _rms_norm(hidden, layer["pre_feedforward_layernorm"], eps)
    gate = jnp.einsum("bth,ih->bti", mlp_input, layer["gate_proj"])
    up = jnp.einsum("bth,ih->bti", mlp_input, layer["up_proj"])
    mlp_output = jnp.einsum("bti,hi->bth", jax.nn.gelu(gate, approximate=True) * up, layer["down_proj"])
    hidden = hidden + _rms_norm(mlp_output, layer["post_feedforward_layernorm"], eps)
    return hidden * layer["layer_scalar"].astype(hidden.dtype)


def text_features(
    params: Mapping[str, Any],
    input_ids: at.Int[at.Array, "b t"],
    attention_mask: at.Bool[at.Array, "b t"],
    *,
    spec: GemmaTextSpec,
    projection_precision: jax.lax.Precision = jax.lax.Precision.HIGHEST,
    mesh: jax.sharding.Mesh | None = None,
    segment_ids: at.Int[at.Array, "b t"] | None = None,
    tensor_parallel: bool = False,
) -> tuple[at.Float[at.Array, "b t d"], at.Bool[at.Array, "b t"]]:
    """Projected per-token features of right-padded prompts: `(text_embeddings, text_embeddings_mask)`.

    Positions past a prompt's tokens are zero, like a precomputed store's padded lookups. With `segment_ids`
    (contiguous runs of positive ids, 0 for padding; it replaces `attention_mask`), each row holds several prompts
    back to back: each attends only within itself and counts its positions from its own first token. With `mesh`,
    each layer's weights are gathered onto every device just before the layer runs, so sharded weights are never
    gathered all at once and activations stay sharded over the batch. With `mesh` and `tensor_parallel` (weights in
    `load_text_encoder_params(..., tensor_parallel=True)`'s layout), weights stay where they are and each layer's
    output is summed over the devices instead.
    """
    num_tokens = input_ids.shape[1]
    dtype = params["embed"].dtype
    replicated = None if mesh is None else jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def gathered(tree: Any) -> Any:
        if replicated is None or tensor_parallel:
            return tree
        return jax.lax.with_sharding_constraint(tree, replicated)

    def whole(hidden: jax.Array) -> jax.Array:
        """A layer's output, summed over the devices and held by each, in the tensor-parallel layout."""
        if replicated is None or not tensor_parallel:
            return hidden
        return jax.lax.with_sharding_constraint(hidden, replicated)

    token_index = jnp.arange(num_tokens)
    if segment_ids is None:
        positions = jnp.broadcast_to(token_index, input_ids.shape)
        same_prompt = attention_mask[:, None, :]
    else:
        attention_mask = segment_ids > 0
        starts_prompt = jnp.concatenate(
            [jnp.ones_like(segment_ids[:, :1], dtype=bool), segment_ids[:, 1:] != segment_ids[:, :-1]], axis=1
        )
        positions = token_index - jax.lax.cummax(jnp.where(starts_prompt, token_index, 0), axis=1)
        same_prompt = (segment_ids[:, :, None] == segment_ids[:, None, :]) & attention_mask[:, None, :]
    allowed = (token_index[None, :, None] >= token_index[None, None, :]) & same_prompt
    sliding_rope = tuple(table[positions] for table in _rope_tables(spec, num_tokens, dtype, full=False))
    full_rope = tuple(table[positions] for table in _rope_tables(spec, num_tokens, dtype, full=True))

    def feature_contribution(state: jax.Array, kernel: jax.Array) -> jax.Array:
        state32 = state.astype(jnp.float32)
        normalized = state32 * jax.lax.rsqrt(jnp.mean(jnp.square(state32), axis=-1, keepdims=True) + _FEATURE_NORM_EPS)
        return jnp.einsum(
            "bth,hd->btd",
            normalized.astype(kernel.dtype),
            gathered(kernel),
            precision=projection_precision,
            preferred_element_type=jnp.float32,
        )

    embed_scale = jnp.asarray(math.sqrt(spec.hidden_size), dtype=dtype)
    hidden = whole(jnp.take(params["embed"], input_ids, axis=0) * embed_scale)
    features = feature_contribution(hidden, params["projection_embed"])
    is_last_group = jnp.arange(spec.num_groups) == spec.num_groups - 1

    def sliding_step(carry, inputs):
        hidden, features = carry
        layer, kernel = inputs
        hidden = whole(_decoder_layer(hidden, gathered(layer), spec, sliding_rope, allowed, full=False))
        return (hidden, features + feature_contribution(hidden, kernel)), None

    def group_step(carry, inputs):
        sliding_layers, full_layer, kernels, is_last = inputs
        num_sliding = spec.group_size - 1
        (hidden, features), _ = jax.lax.scan(sliding_step, carry, (sliding_layers, kernels[:num_sliding]))
        hidden = whole(_decoder_layer(hidden, gathered(full_layer), spec, full_rope, allowed, full=True))
        # The model's last hidden state is reported after its final norm.
        state = jnp.where(is_last, _rms_norm(hidden, params["final_norm"], spec.rms_norm_eps), hidden)
        return (hidden, features + feature_contribution(state, kernels[num_sliding])), None

    (_, features), _ = jax.lax.scan(
        group_step,
        (hidden, features),
        (params["sliding"], params["full"], params["projection_layers"], is_last_group),
    )
    out_dim = features.shape[-1]
    features = features * np.float32(math.sqrt(out_dim / spec.hidden_size)) + params["projection_bias"]
    features = jnp.where(attention_mask[..., None], features, 0.0)
    return features.astype(jnp.bfloat16), attention_mask


def packed_text_features(
    params: Mapping[str, Any],
    input_ids: at.Int[at.Array, "b t"],
    latent_text_masks: at.Bool[at.Array, "b s t"],
    **kwargs: Any,
) -> at.Float[at.Array, "b t d"]:
    """`text_features` of `TokenizeLatentPrompts` token buffers, encoding the rows each slot marks as one prompt.

    Each slot's rows must be one contiguous run, disjoint from the other slots' runs, as `TokenizeLatentPrompts` lays
    them out; rows no slot marks are padding.
    """
    slot_numbers = jnp.arange(1, latent_text_masks.shape[1] + 1, dtype=jnp.int32)
    segment_ids = jnp.sum(latent_text_masks.astype(jnp.int32) * slot_numbers[None, :, None], axis=1)
    features, _ = text_features(params, input_ids, segment_ids > 0, segment_ids=segment_ids, **kwargs)
    return features


# =============================================================================
# Online encoder
# =============================================================================


def serving_text_mesh(devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
    """A `(batch, fsdp, tensor)` mesh of 1 x 1 x `len(devices)` for encoding a request's prompts while serving.

    Gemma's weights shard over every device of a mesh (24 GB of bf16 weights fit no single serving chip), and a
    request's one packed row cannot split over the batch axis, so the devices all go to the tensor axis: the weights
    spread over all of them, the encoder runs tensor-parallel, and the row stays whole.
    """
    axis_names = (_sharding.BATCH_AXIS, _sharding.FSDP_AXIS, _sharding.TENSOR_AXIS)
    return jax.sharding.Mesh(
        np.asarray(devices).reshape(1, 1, len(devices)),
        axis_names,
        axis_types=(jax.sharding.AxisType.Auto,) * len(axis_names),
    )


class OnlineLtxTextEncoder:
    """Prompts to LTX-2.5 text features on the accelerator, with Gemma weights sharded over `mesh`.

    `encode` takes (and returns) arrays whose batch dimension is sharded over the mesh's data axes, as the
    trainer and latent producer shard their batches; host NumPy inputs work in a single-process run.
    """

    def __init__(
        self, config: _ltx_prompt_tokens.LtxTextEncoderConfig, mesh: jax.sharding.Mesh, *, tensor_parallel: bool = False
    ) -> None:
        """`tensor_parallel` runs the forward tensor-parallel (see `text_features`): for a serving mesh's one row, not
        for batches sharded over the data axes."""
        self.config = config
        self.mesh = mesh
        self.tokenizer = _ltx_prompt_tokens.prompt_tokenizer(config)
        self.spec, self.params = load_text_encoder_params(config, mesh, tensor_parallel=tensor_parallel)
        data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
        in_shardings = (jax.tree.map(lambda array: array.sharding, self.params), data_sharding, data_sharding)
        forward_settings = {
            "spec": self.spec,
            "projection_precision": _PROJECTION_PRECISIONS[config.projection_precision],
            "mesh": mesh,
            "tensor_parallel": tensor_parallel,
        }
        self._encode = jax.jit(
            functools.partial(text_features, **forward_settings),
            in_shardings=in_shardings,
            out_shardings=(data_sharding, data_sharding),
        )
        self._encode_packed = jax.jit(
            functools.partial(packed_text_features, **forward_settings),
            in_shardings=in_shardings,
            out_shardings=data_sharding,
        )

    def encode(
        self, input_ids: at.Int[at.ArrayLike, "b t"], attention_mask: at.Bool[at.ArrayLike, "b t"]
    ) -> tuple[at.Float[jax.Array, "b t d"], at.Bool[jax.Array, "b t"]]:
        """`(text_embeddings, text_embeddings_mask)` of right-padded `max_tokens`-long prompts; see `text_features`."""
        if input_ids.shape[1] != self.config.max_tokens:
            raise ValueError(f"Expected {self.config.max_tokens} token positions, got {input_ids.shape[1]}.")
        return self._encode(self.params, input_ids, attention_mask)

    def encode_prompts(self, prompts: Sequence[str]) -> tuple[jax.Array, jax.Array]:
        """`encode` of host-tokenized prompts (single-process runs)."""
        return self.encode(*self.tokenizer.tokenize(prompts))

    def attach_packed_text_embeddings(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Replace a `TokenizeLatentPrompts` batch's `text_token_ids` with the `text_embeddings` its slots encode to.

        The result has the keys and layout `PromptTextEmbeddingLookup` attaches with per-latent prompts.
        """
        if _text_embedding_lookup.TEXT_EMBEDDINGS_KEY in batch:
            raise ValueError("The batch already carries text_embeddings; the online text encoder would replace them.")
        batch = dict(batch)
        token_ids = batch.pop(_text_embedding_lookup.TEXT_TOKEN_IDS_KEY)
        if token_ids.shape[1] != self.config.max_tokens:
            raise ValueError(f"Expected {self.config.max_tokens} token positions, got {token_ids.shape[1]}.")
        batch[_text_embedding_lookup.TEXT_EMBEDDINGS_KEY] = self._encode_packed(
            self.params, token_ids, batch[_text_embedding_lookup.LATENT_TEXT_MASKS_KEY]
        )
        return batch
