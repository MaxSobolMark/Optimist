# Prompt variants

Every training instruction rewritten into one house style (the "canonical" form) plus four paraphrases with the
same meaning, so the model sees instructions phrased several ways. The map `{source text: [variants]}` is
the external `prompt_variants.json`. Put the canonical rewrite first in each list.

For offline text features, include every variant in `prompts.json` before running
[`encode`](../../../scripts/encode_ltx25_text_features.py). Pass the same manifest and
`--prompt-variants prompt_variants.json` to `pack`. This copies the map into the store.
Recipes with an online encoder can also use the map directly.

## How they were made

For RoboCOIN, AgiBot World, MolmoAct2 YAM, ABC-130k and AgiBot Beta, a language model rewrote
instructions in batches of 50. A second pass judged each rewrite against its source. Only passing
variants were kept. A source went through a second round if its canonical rewrite failed or fewer
than two paraphrases passed. The final merge removed variants beginning with a place phrase and
normalised case and punctuation.

The first pass covered 25,047 source texts. ABC's human subtask texts went through the same
process, adding 36,699 variants. The text store also included rule-based opposites for RoboCOIN
subtasks, such as “open” for “close”.

The original source lists and generation scripts are outside this release. For new data, check
that each paraphrase preserves the object, action and target before packing the text features.
