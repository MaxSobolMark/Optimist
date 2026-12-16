"""Convert the LTX-2.5 base model into the joint video model's optimist assets.

Writes, under `--output-dir`:

    params/              The `JointLtxDiT` backbone params `PretrainedVideoBackboneWeightLoader` loads under
                         `backbone`: the video stream of `transformer_full/` (audio weights left out, blocks under
                         `blocks`) and the video text connector of `connectors/` (under `text_connector`, blocks
                         unstacked).
    vae_params/          The video VAE, including its per-channel `latents_mean` / `latents_std`.
    text_projection.npz  The connector's `video_text_proj_in` kernel and bias, which turn Gemma-4 hidden states into
                         the per-token text features the training stores hold.
    metadata.json        `backbone_kwargs` for `JointLtxDiT`, the VAE config with its latent statistics, and the
                         source checkpoint's identity.

The backbone and connector parameters must match a `JointLtxDiT` built from `backbone_kwargs` exactly; the
conversion fails on any missing, extra or reshaped one.

For Optimist and Optimist-Base, download and convert just the pinned video VAE and metadata:

    JAX_PLATFORMS=cpu python -m scripts.convert_ltx25_backbone --vae-only

Use --checkpoint-dir to read the same four files offline. Full conversion for training requires a local
Diffusers snapshot, --revision and --output-dir.
"""

import argparse
from collections.abc import Iterator
import contextlib
import hashlib
import json
import logging
import pathlib
import tempfile

from flax import nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

logger = logging.getLogger("convert_ltx25_backbone")

_REPOSITORY = "Lightricks/LTX-2.5-Diffusers"
_REVISION = "a97165959b05f5eb52a9f40f19c55957e334abe9"
# The two small backbone configs are needed for metadata.json. Only the video VAE needs weights.
_VAE_FILES = {
    "transformer_full/config.json": "93a96ad2f29e403ba5fd04689a99460d156b43db164e139fcdf20331a7b1639d",
    "connectors/config.json": "7f4aa822c3352db1d07850da713d1943157601c8769b555cb9243f1c6dfb4e61",
    "vae/config.json": "89c617661a3508476b43860a618c83121a9c6d0f6f110b575830586a871cf7c2",
    "vae/diffusion_pytorch_model.safetensors": "425f0dfa227dee5d0ff3d9720563370810409a439c302ca74f0f944057ce55c5",
}
TRANSFORMER_SUBFOLDER = "transformer_full"
# The LTX-2.5 pipeline's `max_sequence_length`: the connector's context length.
TEXT_CONTEXT_LENGTH = 1024
# maxdiffusion's name for the checkpoint's "gelu-approximate": its "gelu" is `jax.nn.gelu`, the tanh approximation.
_MAXDIFFUSION_ACTIVATION_FN = "gelu"

# Transformer settings the joint backbone hard-wires; the checkpoint must agree.
_REQUIRED_TRANSFORMER_CONFIG = {
    "gated_attn": True,
    "cross_attn_mod": True,
    "use_prompt_embeddings": False,
    "use_keyframes_abs_pos_embedding": True,
    "rope_type": "split",
    "qk_norm": "rms_norm_across_heads",
    "patch_size": 1,
    "patch_size_t": 1,
    "norm_elementwise_affine": False,
    "timestep_scale_multiplier": 1000,
    "cross_attn_timestep_scale_multiplier": 1000,
    "activation_fn": "gelu-approximate",
}
_REQUIRED_CONNECTOR_CONFIG = {
    "per_modality_projections": True,
    "rope_type": "split",
    "video_gated_attn": True,
    "causal_temporal_positioning": False,
}


def _read_config(checkpoint_dir: pathlib.Path, subfolder: str) -> dict:
    """A Diffusers `config.json` without its private (`_`-prefixed) bookkeeping keys."""
    config = json.loads((checkpoint_dir / subfolder / "config.json").read_text())
    return {key: value for key, value in config.items() if not key.startswith("_")}


def _check_required(config: dict, required: dict, name: str) -> None:
    mismatched = {key: (config.get(key), value) for key, value in required.items() if config.get(key) != value}
    if mismatched:
        raise ValueError(
            f"{name} config differs from what the joint LTX backbone assumes (got, expected): {mismatched}"
        )


def _backbone_kwargs(transformer_config: dict, connector_config: dict) -> dict:
    _check_required(transformer_config, _REQUIRED_TRANSFORMER_CONFIG, "transformer")
    _check_required(connector_config, _REQUIRED_CONNECTOR_CONFIG, "connector")
    if connector_config["rope_theta"] != transformer_config["rope_theta"]:
        raise ValueError("The joint backbone shares one RoPE theta between the transformer and the connector.")
    if connector_config["rope_double_precision"] != transformer_config["rope_double_precision"]:
        raise ValueError("The joint backbone shares one RoPE precision between the transformer and the connector.")
    if connector_config["video_hidden_dim"] != transformer_config["cross_attention_dim"]:
        raise ValueError("The video connector's width must equal the transformer's cross-attention width.")
    return {
        "in_channels": transformer_config["in_channels"],
        "out_channels": transformer_config["out_channels"],
        "num_attention_heads": transformer_config["num_attention_heads"],
        "attention_head_dim": transformer_config["attention_head_dim"],
        "cross_attention_dim": transformer_config["cross_attention_dim"],
        "num_layers": transformer_config["num_layers"],
        "activation_fn": _MAXDIFFUSION_ACTIVATION_FN,
        "norm_eps": transformer_config["norm_eps"],
        "attention_bias": transformer_config["attention_bias"],
        "attention_out_bias": transformer_config["attention_out_bias"],
        "ff_bias": transformer_config["ff_bias"],
        "rope_theta": transformer_config["rope_theta"],
        "rope_double_precision": transformer_config["rope_double_precision"],
        "causal_offset": transformer_config["causal_offset"],
        "vae_scale_factors": list(transformer_config["vae_scale_factors"]),
        "pos_embed_max_pos": transformer_config["pos_embed_max_pos"],
        "base_height": transformer_config["base_height"],
        "base_width": transformer_config["base_width"],
        "text_context_length": TEXT_CONTEXT_LENGTH,
        "connector_num_layers": connector_config["video_connector_num_layers"],
        "connector_num_attention_heads": connector_config["video_connector_num_attention_heads"],
        "connector_attention_head_dim": connector_config["video_connector_attention_head_dim"],
        "connector_num_learnable_registers": connector_config["video_connector_num_learnable_registers"],
        "connector_rope_base_seq_len": connector_config["connector_rope_base_seq_len"],
    }


def _prepare_vae_files(source: pathlib.Path | None, directory: pathlib.Path, **hub_options: str | bool | None) -> None:
    """Expose only verified inputs so an old shard index cannot redirect the loader."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import GatedRepoError

    for name, expected in _VAE_FILES.items():
        if source is None:
            try:
                path = pathlib.Path(hf_hub_download(_REPOSITORY, filename=name, revision=_REVISION, **hub_options))
            except GatedRepoError as error:
                raise RuntimeError(
                    f"Request access at https://huggingface.co/{_REPOSITORY} and run 'hf auth login', "
                    "or pass --checkpoint-dir with a local snapshot."
                ) from error
        else:
            path = source / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name} at {_REVISION}: expected {expected}, got {actual}")
        link = directory / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(path.resolve())


@contextlib.contextmanager
def _use_local_checkpoint(checkpoint_dir: pathlib.Path) -> Iterator[None]:
    """Point the maxdiffusion LTX loaders, which fetch through `hf_hub_download`, at the local download."""
    from huggingface_hub.utils import EntryNotFoundError
    import maxdiffusion.models.ltx2.ltx2_utils as ltx2_utils

    def local_file(repo_id, *, subfolder=None, filename, **unused_kwargs):
        del repo_id, unused_kwargs
        path = checkpoint_dir / (subfolder or "") / filename
        if not path.exists():
            raise EntryNotFoundError(f"{path} does not exist.")
        return str(path)

    original = ltx2_utils.hf_hub_download
    ltx2_utils.hf_hub_download = local_file
    try:
        yield
    finally:
        ltx2_utils.hf_hub_download = original


def _pure_param_shapes(module_factory) -> dict:
    """The parameter tree of `module_factory()`'s module, built abstractly."""
    module = nnx.eval_shape(module_factory)
    return nnx.state(module, nnx.Param).to_pure_dict()


def _convert_transformer(checkpoint_dir: pathlib.Path, transformer_config: dict) -> dict:
    from maxdiffusion.models.ltx2.ltx2_utils import load_transformer_weights
    from maxdiffusion.models.ltx2.transformer_ltx2 import LTX2VideoTransformer3DModel

    native_kwargs = {
        **transformer_config,
        "activation_fn": _MAXDIFFUSION_ACTIVATION_FN,
        "video_only": True,
        "scan_layers": False,
        "attention_kernel": "dot_product",
    }
    shapes = _pure_param_shapes(lambda: LTX2VideoTransformer3DModel(rngs=nnx.Rngs(0), **native_kwargs))
    params = load_transformer_weights(
        str(checkpoint_dir),
        shapes,
        "cpu",
        scan_layers=False,
        subfolder=TRANSFORMER_SUBFOLDER,
        cast_dtype_fn=lambda key: jnp.bfloat16,
    )
    params["blocks"] = params.pop("transformer_blocks")
    return params


def _convert_connector(checkpoint_dir: pathlib.Path) -> tuple[dict, dict]:
    """The unstacked video connector for `text_connector`, and the `video_text_proj_in` projection."""
    from maxdiffusion.models.ltx2.ltx2_utils import load_connector_weights
    from maxdiffusion.models.ltx2.text_encoders.text_encoders_ltx2 import LTX2AudioVideoGemmaTextEncoder

    shapes = _pure_param_shapes(
        lambda: LTX2AudioVideoGemmaTextEncoder.from_config(
            str(checkpoint_dir), subfolder="connectors", rngs=nnx.Rngs(0)
        )
    )
    params = load_connector_weights(str(checkpoint_dir), shapes, "cpu", subfolder="connectors")
    video_connector = params["video_embeddings_connector"]
    stacked = video_connector.pop("stacked_blocks")
    num_layers = jax.tree.leaves(stacked)[0].shape[0]
    video_connector["blocks"] = {
        layer: jax.tree.map(lambda x, layer=layer: x[layer], stacked) for layer in range(num_layers)
    }
    bfloat16_connector = jax.tree.map(lambda x: np.asarray(x).astype(jnp.bfloat16), video_connector)
    return bfloat16_connector, jax.tree.map(np.asarray, params["video_text_proj_in"])


def _convert_vae(checkpoint_dir: pathlib.Path, vae_config: dict) -> dict:
    from maxdiffusion.models.ltx2.autoencoder_kl_ltx2 import LTX2VideoAutoencoderKL
    from maxdiffusion.models.ltx2.ltx2_utils import load_vae_weights

    shapes = _pure_param_shapes(lambda: LTX2VideoAutoencoderKL(rngs=nnx.Rngs(0), **vae_config))
    params = load_vae_weights(str(checkpoint_dir), shapes, "cpu", subfolder="vae")
    return jax.tree.map(np.asarray, params)


def _check_against_joint_backbone(backbone_params: dict, backbone_kwargs: dict) -> None:
    """Every pretrained parameter of a joint backbone built from `backbone_kwargs` comes from the conversion."""
    from maxdiffusion.models.ltx2.transformer_ltx2_joint import JointLtxDiT

    shapes = _pure_param_shapes(
        lambda: JointLtxDiT(
            rngs=nnx.Rngs(0),
            action_dim=1,
            action_horizon=1,
            frame_rate=1.0,
            action_steps_per_second=1.0,
            candidate_action_token_layout="none",
            **backbone_kwargs,
        )
    )
    expected = {path: leaf.shape for path, leaf in flax.traverse_util.flatten_dict(shapes).items()}
    converted = {path: leaf.shape for path, leaf in flax.traverse_util.flatten_dict(backbone_params).items()}
    if expected != converted:
        missing = sorted(set(expected) - set(converted))
        extra = sorted(set(converted) - set(expected))
        wrong = sorted(path for path in set(expected) & set(converted) if expected[path] != converted[path])
        raise ValueError(
            f"Converted params differ from JointLtxDiT: missing={missing[:10]} extra={extra[:10]} shape={wrong[:10]}"
        )


def _save_params(directory: pathlib.Path, params: dict) -> None:
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(directory.resolve(), {"params": params})


def _convert(checkpoint_dir: pathlib.Path, output_dir: pathlib.Path, revision: str, *, vae_only: bool) -> None:
    transformer_config = _read_config(checkpoint_dir, TRANSFORMER_SUBFOLDER)
    connector_config = _read_config(checkpoint_dir, "connectors")
    vae_config = _read_config(checkpoint_dir, "vae")
    backbone_kwargs = _backbone_kwargs(transformer_config, connector_config)
    with _use_local_checkpoint(checkpoint_dir):
        if not vae_only:
            logger.info("Converting the video stream of %s", TRANSFORMER_SUBFOLDER)
            backbone_params = _convert_transformer(checkpoint_dir, transformer_config)
            logger.info("Converting the video text connector")
            backbone_params["text_connector"], text_projection = _convert_connector(checkpoint_dir)
            _check_against_joint_backbone(backbone_params, backbone_kwargs)
        logger.info("Converting the video VAE")
        vae_params = _convert_vae(checkpoint_dir, vae_config)

    output_dir.mkdir(parents=True)
    if not vae_only:
        _save_params(output_dir / "params", backbone_params)
        np.savez(
            output_dir / "text_projection.npz",
            kernel=np.asarray(text_projection["kernel"], np.float32),
            bias=np.asarray(text_projection["bias"], np.float32),
        )
    _save_params(output_dir / "vae_params", vae_params)
    metadata = {
        "backbone_kwargs": backbone_kwargs,
        "vae_config": {
            **vae_config,
            "latents_mean": np.asarray(vae_params["latents_mean"], np.float64).tolist(),
            "latents_std": np.asarray(vae_params["latents_std"], np.float64).tolist(),
        },
        "source": {
            "repository": _REPOSITORY,
            "revision": revision,
            "transformer_subfolder": TRANSFORMER_SUBFOLDER,
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    logger.info("Wrote %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae-only", action="store_true", help="Prepare the pinned video VAE and serving metadata.")
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, help="Local Diffusers snapshot instead of a download.")
    parser.add_argument("--revision", help="The HF revision the local download was taken at.")
    parser.add_argument("--output-dir", type=pathlib.Path, help="New directory (VAE mode defaults to serving path).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.vae_only:
        if args.revision is not None and args.revision != _REVISION:
            parser.error(f"--vae-only requires revision {_REVISION}")
    elif not (args.checkpoint_dir and args.revision and args.output_dir):
        parser.error("Full conversion requires --checkpoint-dir, --revision and --output-dir.")
    output_dir = args.output_dir or pathlib.Path("checkpoints/ltx_serve/ltx25_backbone")
    if output_dir.exists() or output_dir.is_symlink():
        parser.error(f"{output_dir} already exists. Use a fresh --output-dir.")
    if args.vae_only:
        with tempfile.TemporaryDirectory() as tmp:
            verified = pathlib.Path(tmp)
            _prepare_vae_files(args.checkpoint_dir, verified)
            _convert(verified, output_dir, _REVISION, vae_only=True)
    else:
        _convert(args.checkpoint_dir, output_dir, args.revision, vae_only=False)


if __name__ == "__main__":
    main()
