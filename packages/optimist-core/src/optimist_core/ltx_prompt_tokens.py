"""The LTX-2.5 text encoder's settings and its host-side tokenizer: what a data pipeline needs to hand the encoder its
prompts, without the Gemma network (`ltx_text_encoder`).

* `PromptTokenizer` tokenizes on the host (the Gemma 4 `tokenizer.json`, special tokens added, right-padded to
  `max_tokens`) and is picklable for data-loader workers.
* `TokenizeLatentPrompts` is the data transform that packs a sample's prompt and its latents' prompts into one token
  buffer, laid out as `PromptTextEmbeddingLookup` packs their precomputed features; unlike strings, the tokens survive
  the collate. `EchoLatentPromptSlots` records which prompt each latent read.
"""

from collections.abc import Sequence
import dataclasses
import hashlib
import json
import logging
from typing import Any, Literal

import numpy as np

from optimist_core import array_typing as at
from optimist_core import text_embedding_lookup as _text_embedding_lookup
import optimist_core.download as _download
import optimist_core.prompt_text as _prompt_text

logger = logging.getLogger(__name__)

# The policy metadata entry through which a server that tokenizes the prompts itself names its tokenizer, so a client
# that counts each prompt's text rows can check that it counts with the same one.
PROMPT_TOKENIZER_SHA256_METADATA_KEY = "prompt_tokenizer_sha256"
TOKENIZER_SUBDIR = "tokenizer"
# Any in-vocabulary id serves: padding is masked out of attention and zeroed in the features.
PAD_TOKEN_ID = 0


@dataclasses.dataclass(frozen=True)
class LtxTextEncoderConfig:
    """Where the Gemma 4 text encoder lives and how to run it."""

    encoder_path: str
    """Local or gs:// directory in the HF pipeline layout: `text_encoder/` (config.json + safetensors) and
    `tokenizer/` (tokenizer.json)."""
    projection_path: str
    """Local or gs:// `text_projection.npz` (`kernel` `[width * (layers + 1), out_dim]`, `bias` `[out_dim]`)."""
    max_tokens: int = 128
    """Text context length; the model's `text_context_length`. Longer prompts are an error."""
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    """Gemma weight and activation dtype, as the reference encoder runs it."""
    projection_dtype: Literal["float32", "bfloat16"] = "float32"
    """Projection kernel and input dtype (accumulation is float32). The reference projects in float32; bfloat16
    halves the projection's memory and gather traffic (1.5 instead of 3 GB) and its TPU matmul passes."""
    projection_precision: Literal["default", "high", "highest"] = "highest"
    """Matmul precision of a float32 projection (the reference projects in full float32)."""


# =============================================================================
# Tokenizer
# =============================================================================


class PromptTokenizer:
    """The Gemma 4 tokenizer on the host: prompts to right-padded token ids, as the reference tokenizes them.

    Loads `tokenizer.json` lazily, so instances pickle cheaply into data-loader workers.
    """

    def __init__(self, tokenizer_dir: str, max_tokens: int) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}.")
        self.tokenizer_dir = tokenizer_dir
        self.max_tokens = max_tokens
        self._tokenizer: Any = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_tokenizer": None}

    def _ensure_loaded(self) -> Any:
        if self._tokenizer is None:
            import tokenizers

            tokenizer = tokenizers.Tokenizer.from_file(
                str(_download.maybe_download(_text_embedding_lookup.join_path(self.tokenizer_dir, "tokenizer.json")))
            )
            tokenizer.no_padding()
            tokenizer.no_truncation()
            self._tokenizer = tokenizer
        return self._tokenizer

    def file_sha256(self) -> str:
        """The hex SHA-256 of the `tokenizer.json` this tokenizer loads: its identity, which a client can compare."""
        tokenizer_file = _download.maybe_download(
            _text_embedding_lookup.join_path(self.tokenizer_dir, "tokenizer.json")
        )
        return hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()

    def token_ids(self, prompt: str) -> list[int]:
        """The prompt's token ids, special tokens included, untruncated."""
        return self._ensure_loaded().encode(prompt.strip(), add_special_tokens=True).ids

    def count_tokens(self, prompt: str) -> int:
        """How many of the `max_tokens` text rows the prompt takes."""
        return len(self.token_ids(prompt))

    def tokenize(self, prompts: Sequence[str]) -> tuple[at.Int[np.ndarray, "b t"], at.Bool[np.ndarray, "b t"]]:
        """Token ids `[b, max_tokens]` (int32) and their mask, each prompt's tokens first, then padding."""
        token_ids = np.full((len(prompts), self.max_tokens), PAD_TOKEN_ID, dtype=np.int32)
        token_mask = np.zeros((len(prompts), self.max_tokens), dtype=bool)
        for row, prompt in enumerate(prompts):
            ids = self.token_ids(prompt)
            if len(ids) > self.max_tokens:
                raise ValueError(f"Prompt has {len(ids)} tokens, more than max_tokens {self.max_tokens}: {prompt!r}")
            token_ids[row, : len(ids)] = ids
            token_mask[row, : len(ids)] = True
        return token_ids, token_mask


def prompt_tokenizer(config: LtxTextEncoderConfig) -> PromptTokenizer:
    """The tokenizer of `config`'s text encoder."""
    return PromptTokenizer(_text_embedding_lookup.join_path(config.encoder_path, TOKENIZER_SUBDIR), config.max_tokens)


@dataclasses.dataclass(frozen=True)
class TokenizeLatentPrompts:
    """Data transform packing a sample's `prompt` and its `latent_prompts` into one `max_tokens` token buffer.

    The layout is the one `PromptTextEmbeddingLookup` packs precomputed features into: the prompt's tokens first,
    then each newly slotted latent prompt's (prompts are told apart after the lookup's normalization). It emits
    `text_token_ids` `[max_tokens]`, `text_embeddings_mask` (the prompt's rows), `latent_text_masks`
    `[num_slots, max_tokens]` and `latent_text_slots` `[latents]`, and consumes `latent_prompts` and
    `text_embedding_lookup.VERBATIM_PROMPTS_KEY`. A latent whose prompt finds no free slot or rows reads the previous
    latent's prompt, as in training, unless `forbid_overflow` makes that an error: a server that must give every
    latent exactly the prompt its frames name cannot let one read another's (and a latent that falls back before any
    slot is taken would read slot 0, the experts' prompt).
    """

    tokenizer: PromptTokenizer
    num_slots: int
    forbid_overflow: bool = False

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "prompt" not in data or "latent_prompts" not in data:
            raise KeyError("TokenizeLatentPrompts expects 'prompt' and 'latent_prompts' fields.")
        latent_prompts = data["latent_prompts"]
        data = {
            key: value
            for key, value in data.items()
            if key not in ("latent_prompts", _text_embedding_lookup.VERBATIM_PROMPTS_KEY)
        }
        max_tokens = self.tokenizer.max_tokens
        token_ids = np.full(max_tokens, PAD_TOKEN_ID, dtype=np.int32)
        slot_masks = np.zeros((self.num_slots, max_tokens), dtype=bool)
        prompt = _text_embedding_lookup.prompt_to_string(data["prompt"])
        prompt_ids = self.tokenizer.token_ids(prompt)
        if len(prompt_ids) > max_tokens:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens, more than max_tokens {max_tokens}: {prompt!r}")
        token_ids[: len(prompt_ids)] = prompt_ids
        slot_masks[0, : len(prompt_ids)] = True
        num_rows = len(prompt_ids)
        slot_of_prompt = {_prompt_text.normalize_prompt(prompt): 0}
        latent_slots = []
        slot = 0
        for latent_prompt in latent_prompts:
            latent_text = _text_embedding_lookup.prompt_to_string(latent_prompt)
            key = _prompt_text.normalize_prompt(latent_text)
            if key not in slot_of_prompt and len(slot_of_prompt) < self.num_slots:
                ids = self.tokenizer.token_ids(latent_text)
                if num_rows + len(ids) <= max_tokens:
                    new_slot = len(slot_of_prompt)
                    token_ids[num_rows : num_rows + len(ids)] = ids
                    slot_masks[new_slot, num_rows : num_rows + len(ids)] = True
                    num_rows += len(ids)
                    slot_of_prompt[key] = new_slot
            if self.forbid_overflow and key not in slot_of_prompt:
                raise ValueError(
                    f"The latent prompt {latent_text!r} finds no free slot or text rows: {len(slot_of_prompt)} of "
                    f"{self.num_slots} slots and {num_rows} of {max_tokens} rows are taken."
                )
            slot = slot_of_prompt.get(key, slot)
            latent_slots.append(slot)
        return {
            **data,
            _text_embedding_lookup.TEXT_TOKEN_IDS_KEY: token_ids,
            _text_embedding_lookup.TEXT_EMBEDDINGS_MASK_KEY: slot_masks[0].copy(),
            _text_embedding_lookup.LATENT_TEXT_MASKS_KEY: slot_masks,
            _text_embedding_lookup.LATENT_TEXT_SLOTS_KEY: np.asarray(latent_slots, dtype=np.int32),
        }


@dataclasses.dataclass(frozen=True)
class EchoLatentPromptSlots:
    """Serving transform, run after `TokenizeLatentPrompts`: reports what the experts and each latent will read.

    It turns the plan `ScheduledLatentPrompts` left into `LATENT_PROMPT_ECHO_KEY`, a JSON string holding the
    episode prompt (slot 0, which the experts read), the prompt each latent's frames gave it (`latent_prompts`), the
    slot each latent reads (`latent_slots`) with every slot's prompt (`slot_prompts`) and the prompt each latent
    reads through it (`latent_prompts_read`), and the latents whose own prompt found no slot or no rows left in the
    buffer (`overflow_latents`), which read the previous latent's prompt instead, as in training. Such a latent also
    logs a warning.

    A slot's prompt is its first reader's own: `TokenizeLatentPrompts` opens a slot at the first latent whose prompt
    it has not seen and never reuses a slot for another prompt.
    """

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        plan = data[_text_embedding_lookup.LATENT_PROMPT_PLAN_KEY]
        latent_prompts: list[str] = plan["latent_prompts"]
        latent_slots: list[int] = np.asarray(data[_text_embedding_lookup.LATENT_TEXT_SLOTS_KEY]).tolist()
        if len(latent_prompts) != len(latent_slots):
            raise ValueError(f"{len(latent_prompts)} latent prompts were planned but {len(latent_slots)} slots chosen.")
        episode_prompt = _text_embedding_lookup.prompt_to_string(data["prompt"])
        slot_prompts = {0: episode_prompt}
        for latent_prompt, slot in zip(latent_prompts, latent_slots, strict=True):
            slot_prompts.setdefault(slot, latent_prompt)
        normalize = _prompt_text.normalize_prompt
        overflow_latents = [
            latent
            for latent, (latent_prompt, slot) in enumerate(zip(latent_prompts, latent_slots, strict=True))
            if normalize(latent_prompt) != normalize(slot_prompts[slot])
        ]
        if overflow_latents:
            logger.warning(
                "Latents %s read the previous latent's prompt: their own prompts %s found no free slot or text rows "
                "in the %d-token buffer.",
                overflow_latents,
                [latent_prompts[latent] for latent in overflow_latents],
                np.asarray(data[_text_embedding_lookup.LATENT_TEXT_MASKS_KEY]).shape[1],
            )
        num_slots = np.asarray(data[_text_embedding_lookup.LATENT_TEXT_MASKS_KEY]).shape[0]
        # Slot 0 holds the episode prompt, which is what the experts read, so the two entries carry one value; they name
        # two roles, so a reader checks the one it means.
        echo = {
            "episode_prompt": episode_prompt,
            "experts_prompt": episode_prompt,
            "latent_prompts": latent_prompts,
            "latent_slots": latent_slots,
            "slot_prompts": [slot_prompts.get(slot, "") for slot in range(num_slots)],
            "latent_prompts_read": [slot_prompts[slot] for slot in latent_slots],
            "overflow_latents": overflow_latents,
            **{key: value for key, value in plan.items() if key != "latent_prompts"},
        }
        remaining = {key: value for key, value in data.items() if key != _text_embedding_lookup.LATENT_PROMPT_PLAN_KEY}
        return {**remaining, _text_embedding_lookup.LATENT_PROMPT_ECHO_KEY: json.dumps(echo)}
