# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Precomputes LTX-2.5 text-encoder (Gemma 4) hidden states for maxdiffusion's `precomputed_text_encoder_states`.

Matches the text-encoder branch of `LTX2Pipeline._get_gemma_prompt_embeds` (`pipelines/ltx2/ltx2_pipeline.py`),
which reads the output through `load_precomputed_text_encoder_states`: prompts are stripped, left-padded to
`max_sequence_length`, and every hidden state the text encoder returns (embedding output plus each decoder
layer) is kept. Output `.npz`: `prompts` (N,), `hidden_states` (N, seq_len, hidden_size, num_hidden_states) as
raw bfloat16 bits in uint16, `attention_mask` (N, seq_len) int8.

Usage: python precompute_gemma4_states.py OUTPUT.npz PROMPTS.txt [--model Lightricks/LTX-2.5-Diffusers]
    [--max-sequence-length 1024]
PROMPTS.txt holds one prompt per line; include the negative prompt (an empty line encodes ""). Duplicate prompts
are encoded once. The text encoder runs on CUDA.

Gemma 4 needs transformers>=5, which maxdiffusion's own environment does not pin, so run this in a separate
environment, e.g. `uv run --no-project --with "transformers>=5" --with torch python precompute_gemma4_states.py ...`.
"""

import argparse

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers import Gemma4UnifiedForConditionalGeneration


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("output")
  parser.add_argument("prompts_file")
  parser.add_argument("--model", default="Lightricks/LTX-2.5-Diffusers")
  parser.add_argument("--max-sequence-length", type=int, default=1024)
  args = parser.parse_args()

  with open(args.prompts_file) as f:
    unique_prompts = list(dict.fromkeys(line.strip() for line in f))

  tokenizer = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
  tokenizer.padding_side = "left"
  if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
  text_encoder = (
      Gemma4UnifiedForConditionalGeneration.from_pretrained(args.model, subfolder="text_encoder", torch_dtype=torch.bfloat16)
      .to("cuda")
      .eval()
  )

  hidden_states_per_prompt, attention_mask_per_prompt = [], []
  for prompt in unique_prompts:
    inputs = tokenizer(
        [prompt],
        padding="max_length",
        max_length=args.max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    with torch.no_grad():
      outputs = text_encoder(
          input_ids=inputs.input_ids.to("cuda"),
          attention_mask=inputs.attention_mask.to("cuda"),
          output_hidden_states=True,
      )
    states = torch.stack(outputs.hidden_states, dim=-1).to(torch.bfloat16)[0]
    # NumPy has no bfloat16, so the raw bits are stored as uint16.
    states_bits = states.view(torch.int16).cpu().numpy().view(np.uint16)
    hidden_states_per_prompt.append(states_bits)
    attention_mask_per_prompt.append(inputs.attention_mask[0].numpy().astype(np.int8))
    print(f"encoded {prompt[:60]!r}: states {tuple(states.shape)}, {int(inputs.attention_mask.sum())} real tokens")

  np.savez(
      args.output,
      prompts=np.array(unique_prompts),
      hidden_states=np.stack(hidden_states_per_prompt),
      attention_mask=np.stack(attention_mask_per_prompt),
  )
  print(f"saved {len(unique_prompts)} prompts to {args.output}")


if __name__ == "__main__":
  main()
