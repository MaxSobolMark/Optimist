"""Nearest training prompts to a free-form instruction.

Run as a script, this embeds every distinct prompt of a filtered index with a small sentence-embedding
model and writes the embeddings to a sidecar file. When the index's training config rewrites prompts,
each prompt's canonical rewrite and paraphrases are embedded too, so an instruction worded like any
text the model trains on finds its source prompt. The server loads that file, embeds each typed
instruction with the same model, and ranks the training prompts by the best blend of embedding
similarity and word overlap over each prompt's texts.

The word-overlap term exists because sentence embeddings place instructions that differ in one
decisive word ("left arm" / "right arm", "red" / "blue") almost on top of each other; shared words
break those ties in favour of the literal wording.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import pathlib
import re
import sqlite3
from typing import TYPE_CHECKING, Any

import numpy as np

from apps.dataset_exploration_webapp.index import RewriteStatus
from apps.dataset_exploration_webapp.index import load_prompt_variants
from apps.dataset_exploration_webapp.index import read_provenance

if TYPE_CHECKING:
    import optimist_core.array_typing as at

MODEL_NAME = "BAAI/bge-small-en-v1.5"
LEXICAL_WEIGHT = 0.3

# Maps texts to unit-norm sentence embeddings, one row per text.
type Encoder = Callable[[Sequence[str]], at.Float[np.ndarray, "texts embedding_dim"]]


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


class SentenceEncoder:
    """Unit-norm sentence embeddings from a BERT-style retrieval model's [CLS] state."""

    def __init__(self, model_name: str):
        # Imported here so the server loads torch and transformers only when instruction search is enabled.
        import torch
        import transformers

        self.torch = torch
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        self.model = transformers.AutoModel.from_pretrained(model_name).eval()

    def __call__(self, texts: Sequence[str], batch_size: int = 256) -> at.Float[np.ndarray, "texts embedding_dim"]:
        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                tokens = self.tokenizer(
                    list(texts[start : start + batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                sentence_state = self.model(**tokens).last_hidden_state[:, 0]
                batches.append(self.torch.nn.functional.normalize(sentence_state, dim=-1).numpy())
        return np.concatenate(batches).astype(np.float32)


class PromptSearch:
    """Ranks source prompts by their best-scoring searched text.

    `embeddings[i]` encodes `texts[i]`, which belongs to `prompts[text_prompt_indices[i]]`; every prompt
    needs at least one text. Without `texts`, each prompt is its only text.
    """

    def __init__(
        self,
        prompts: Sequence[str],
        embeddings: at.Float[np.ndarray, "texts embedding_dim"],
        encoder: Encoder,
        texts: Sequence[str] | None = None,
        text_prompt_indices: Sequence[int] | at.Int[np.ndarray, " texts"] | None = None,
    ):
        self.prompts = list(prompts)
        self.texts = self.prompts if texts is None else list(texts)
        self.text_prompt_indices = (
            np.arange(len(self.prompts)) if text_prompt_indices is None else np.asarray(text_prompt_indices)
        )
        if embeddings.ndim != 2 or len(embeddings) != len(self.texts):
            raise ValueError("Expected one embedding row per prompt or searched text")
        if len(self.text_prompt_indices) != len(self.texts) or set(self.text_prompt_indices.tolist()) != set(
            range(len(prompts))
        ):
            raise ValueError("Every searched text must belong to a prompt, and every prompt needs a text")
        self.embeddings = embeddings.astype(np.float32)
        self.encoder = encoder
        self.text_words = [words(text) for text in self.texts]

    @classmethod
    def load(cls, path: pathlib.Path) -> PromptSearch:
        """Load a file written by `main`; files without `texts` hold one text per prompt."""
        with np.load(path) as stored:
            texts = stored.get("texts")
            return cls(
                stored["prompts"].tolist(),
                stored["embeddings"],
                SentenceEncoder(str(stored["model"])),
                None if texts is None else texts.tolist(),
                stored.get("text_prompts"),
            )

    def nearest(self, query: str, count: int) -> list[dict[str, Any]]:
        """Up to `count` distinct prompts by descending score, each scored by its best-scoring text.

        Each match holds the prompt, that text (`matched_text`), the blended `score`, the embedding cosine
        similarity (`semantic`) and the word-set Jaccard overlap (`lexical`).
        """
        semantic = self.embeddings @ self.encoder([query])[0]
        query_words = words(query)
        lexical = np.fromiter(
            (
                len(query_words & text_words) / len(query_words | text_words) if query_words | text_words else 0.0
                for text_words in self.text_words
            ),
            dtype=np.float32,
            count=len(self.texts),
        )
        score = (1 - LEXICAL_WEIGHT) * semantic + LEXICAL_WEIGHT * lexical
        matches = []
        seen: set[int] = set()
        # A stable sort breaks score ties by stored text order: source prompts alphabetically, then rewrites.
        for index in np.argsort(-score, kind="stable"):
            prompt_index = int(self.text_prompt_indices[index])
            if prompt_index in seen:
                continue
            seen.add(prompt_index)
            matches.append(
                {
                    "prompt": self.prompts[prompt_index],
                    "matched_text": self.texts[index],
                    "score": float(score[index]),
                    "semantic": float(semantic[index]),
                    "lexical": float(lexical[index]),
                }
            )
            if len(matches) == count:
                break
        return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        raise ValueError("The output must be an .npz path")
    if args.output.exists():
        raise ValueError("Use a new output path")
    with sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True) as connection:
        prompt_datasets: dict[str, set[str]] = {}
        for prompt, dataset in connection.execute("SELECT DISTINCT prompt, dataset FROM segments ORDER BY prompt"):
            prompt_datasets.setdefault(prompt, set()).add(dataset)
        provenance = read_provenance(connection)
    prompts = list(prompt_datasets)
    texts, text_prompt_indices = list(prompts), list(range(len(prompts)))
    prompt_variants = None if provenance is None else load_prompt_variants(provenance["config"])
    if prompt_variants is not None:
        for prompt_index, prompt in enumerate(prompts):
            rewrites = prompt_variants.describe(prompt, prompt_datasets[prompt])
            if rewrites["status"] is not RewriteStatus.REWRITTEN:
                continue
            for text in dict.fromkeys(rewrites["variants"]):
                if text != prompt:
                    texts.append(text)
                    text_prompt_indices.append(prompt_index)
    print(f"Embedding {len(prompts)} prompts and {len(texts) - len(prompts)} rewrites with {args.model}", flush=True)
    embeddings = SentenceEncoder(args.model)(texts)
    np.savez_compressed(
        args.output,
        prompts=np.array(prompts),
        texts=np.array(texts),
        text_prompts=np.array(text_prompt_indices),
        embeddings=embeddings,
        model=np.array(args.model),
    )
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
