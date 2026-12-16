"""Build an LTX-2.5 text store: the per-token text features the joint LTX backbone's frozen connector reads.

The LTX-2.5 pipeline encodes a prompt with Gemma 4, left-padded to 1024 tokens, and feeds the hidden states of
every layer through `video_text_proj_in` (after a per-token, per-layer RMS norm and a width rescale) into the video
connector, which replaces the padding with its learned registers. The features of the prompt's own tokens do not
depend on the padding tokens, which the attention mask hides, only on the fixed 1024-token length that sets their
positions. A store therefore keeps only those rows, as a valid-token pack
(`optimist_core.text_embedding_lookup.write_valid_token_pack`) next to its `prompts.json` manifest (each
prompt key with its text, the dataset's `meta/prompts.json`) and, for a dataset with prompt variants, its
`prompt_variants.json`; `JointLtxDiT` pads them to its text connector's context.

Two stages, run in two environments:

    encode  Gemma 4 needs transformers>=5 and a GPU (`uv run --no-project --with "transformers>=5" --with torch`):
            encodes one shard of the manifest's distinct prompts into `<work_dir>/shard_<i>.npz`.
    pack    The optimist environment: writes the store from the shards, with the manifest and any prompt variants.

    python scripts/encode_ltx25_text_features.py encode --manifest prompts.json --checkpoint-dir LTX-2.5-Diffusers \\
        --text-projection ltx25_backbone/text_projection.npz --work-dir work --shard 0 --num-shards 8
    python scripts/encode_ltx25_text_features.py pack --manifest prompts.json [--prompt-variants prompt_variants.json] \\
        --work-dir work --num-shards 8 --output-dir ltx25_store --seq-len 128
"""

import argparse
from collections.abc import Mapping
import json
import pathlib
import shutil

import numpy as np

# The LTX-2.5 pipeline's `max_sequence_length`, which fixes the Gemma positions of the prompt tokens.
GEMMA_SEQUENCE_LENGTH = 1024


class _TextFeatureEncoder:
    """Gemma 4 on the GPU and the connector's `video_text_proj_in`: prompts to their tokens' projected features."""

    def __init__(self, checkpoint_dir: pathlib.Path, text_projection: pathlib.Path) -> None:
        import torch
        from transformers import AutoTokenizer
        from transformers import Gemma4UnifiedForConditionalGeneration

        self._tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / "tokenizer")
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._text_encoder = (
            Gemma4UnifiedForConditionalGeneration.from_pretrained(
                checkpoint_dir / "text_encoder", torch_dtype=torch.bfloat16
            )
            .to("cuda")
            .eval()
        )
        with np.load(text_projection) as projection:
            # Flax kernels are [in, out].
            self._projection_kernel = torch.from_numpy(projection["kernel"]).to("cuda")
            self._projection_bias = torch.from_numpy(projection["bias"]).to("cuda")

    def __call__(self, prompts: list[str]) -> list[np.ndarray]:
        """Each prompt's `[tokens, dim]` features, bfloat16 bits as uint16."""
        import torch

        output_dim = self._projection_kernel.shape[1]
        inputs = self._tokenizer(
            [prompt.strip() for prompt in prompts],
            padding="max_length",
            max_length=GEMMA_SEQUENCE_LENGTH,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).to("cuda")
        mask = inputs.attention_mask.bool()
        with torch.no_grad():
            hidden_states = self._text_encoder(
                input_ids=inputs.input_ids, attention_mask=inputs.attention_mask, output_hidden_states=True
            ).hidden_states
            # The prompts' own tokens, batch-major and in order (left padding puts them last; the connector moves
            # them to the front), as `[tokens, width, layers]` like `LTX2AudioVideoGemmaTextEncoder` stacks them.
            stacked = torch.stack([layer[mask] for layer in hidden_states], dim=-1).float()
            num_tokens, width, num_layers = stacked.shape
            normalized = stacked * torch.rsqrt(stacked.square().mean(dim=1, keepdim=True) + 1e-6)
            flattened = normalized.reshape(num_tokens, width * num_layers) * float(np.sqrt(output_dim / width))
            features = flattened @ self._projection_kernel + self._projection_bias
        lengths = mask.sum(dim=1).cpu().numpy()
        features = features.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
        return np.split(features, np.cumsum(lengths)[:-1])


def read_manifest(path: pathlib.Path) -> dict[str, str]:
    """A prompt manifest: each prompt key with its text."""
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, Mapping) or not all(
        isinstance(key, str) and isinstance(text, str) for key, text in manifest.items()
    ):
        raise ValueError(f"{path} must be a JSON object mapping prompt keys to texts.")
    return dict(manifest)


def encode(args: argparse.Namespace) -> None:
    prompts = sorted(set(read_manifest(args.manifest).values()))[args.shard :: args.num_shards]
    encoder = _TextFeatureEncoder(args.checkpoint_dir, args.text_projection)

    texts, lengths, features = [], [], []
    for start in range(0, len(prompts), args.batch_size):
        batch_prompts = prompts[start : start + args.batch_size]
        for prompt, prompt_features in zip(batch_prompts, encoder(batch_prompts), strict=True):
            texts.append(prompt)
            lengths.append(prompt_features.shape[0])
            features.append(prompt_features)
        print(f"shard {args.shard}: encoded {start + len(batch_prompts)}/{len(prompts)}", flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.work_dir / f"shard_{args.shard}.npz",
        prompts=np.asarray(texts, dtype=object),
        lengths=np.asarray(lengths, dtype=np.int64),
        features=np.concatenate(features, axis=0),
    )
    print(f"shard {args.shard}: saved {len(texts)} prompts, at most {max(lengths)} tokens", flush=True)


def pack(args: argparse.Namespace) -> None:
    import ml_dtypes

    from optimist_core import text_embedding_lookup

    manifest = read_manifest(args.manifest)
    shards = [np.load(args.work_dir / f"shard_{shard}.npz", allow_pickle=True) for shard in range(args.num_shards)]
    total_rows = sum(int(shard["lengths"].sum()) for shard in shards)
    longest = max(int(shard["lengths"].max()) for shard in shards)
    if longest > args.seq_len:
        raise ValueError(f"A prompt has {longest} tokens, more than --seq-len {args.seq_len}.")
    dim = shards[0]["features"].shape[1]

    def valid_embeddings():
        for shard in shards:
            offsets = np.concatenate([[0], np.cumsum(shard["lengths"])])
            rows = shard["features"].view(ml_dtypes.bfloat16)
            for index, prompt in enumerate(shard["prompts"]):
                yield str(prompt), np.asarray(rows[offsets[index] : offsets[index + 1]], dtype=np.float32)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    text_embedding_lookup.write_valid_token_pack(
        args.output_dir, manifest, valid_embeddings(), total_rows=total_rows, seq_len=args.seq_len, dim=dim
    )
    # Copied as it is, so a store rebuilt from an existing manifest keeps its bytes.
    shutil.copyfile(args.manifest, args.output_dir / "prompts.json")
    if args.prompt_variants is not None:
        shutil.copyfile(args.prompt_variants, args.output_dir / "prompt_variants.json")
    print(f"Packed {total_rows} rows of {sum(len(shard['prompts']) for shard in shards)} prompts; longest {longest}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    encode_parser = subparsers.add_parser("encode")
    encode_parser.add_argument("--manifest", type=pathlib.Path, required=True)
    encode_parser.add_argument("--checkpoint-dir", type=pathlib.Path, required=True)
    encode_parser.add_argument("--text-projection", type=pathlib.Path, required=True)
    encode_parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    encode_parser.add_argument("--shard", type=int, required=True)
    encode_parser.add_argument("--num-shards", type=int, required=True)
    encode_parser.add_argument("--batch-size", type=int, default=16)
    pack_parser = subparsers.add_parser("pack")
    pack_parser.add_argument("--manifest", type=pathlib.Path, required=True)
    pack_parser.add_argument("--prompt-variants", type=pathlib.Path, help="The dataset's prompt_variants.json, if any.")
    pack_parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    pack_parser.add_argument("--num-shards", type=int, required=True)
    pack_parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    pack_parser.add_argument("--seq-len", type=int, required=True)
    args = parser.parse_args()
    {"encode": encode, "pack": pack}[args.stage](args)


if __name__ == "__main__":
    main()
