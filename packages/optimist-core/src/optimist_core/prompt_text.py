"""Prompt-text rules that training, the server and the robot-side planner all apply.

The module imports only the standard library, so a client that plans prompts without the training stack installed can
apply exactly the rules the server applies.
"""

import re

# Two prompt windows' shared boundary may differ by this much (seconds) without the windows overlapping.
WINDOW_BOUNDARY_TOLERANCE_S = 1e-6


def normalize_prompt(prompt: str) -> str:
    """The key prompts are stored and matched under: lowercase, punctuation and `_` as spaces, whitespace collapsed."""
    normalized_prompt = prompt.strip().lower()
    normalized_prompt = re.sub(r"[^\w\s]+", " ", normalized_prompt)
    normalized_prompt = normalized_prompt.replace("_", " ")
    normalized_prompt = re.sub(r"\s+", " ", normalized_prompt)
    return normalized_prompt.strip()
