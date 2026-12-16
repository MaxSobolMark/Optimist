import subprocess
import sys

import pytest

import optimist_core.prompt_text as prompt_text


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("  Put the Red-Block, in the BOX!  ", "put the red block in the box"),
        ("pick_up the   cup", "pick up the cup"),
        ("left arm: grasp; right arm: hold", "left arm grasp right arm hold"),
        ("", ""),
    ],
)
def test_prompts_are_matched_under_a_lowercase_key_with_punctuation_and_underscores_as_spaces(prompt, expected):
    assert prompt_text.normalize_prompt(prompt) == expected


def test_the_module_imports_none_of_the_training_stack():
    """A robot-side client applies these rules without jax, torch or flax installed."""
    program = (
        "import sys; import optimist_core.prompt_text; "
        "heavy = {'jax', 'torch', 'flax', 'tensorflow'} & {name.split('.')[0] for name in sys.modules}; "
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", program], check=True)
