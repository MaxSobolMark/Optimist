"""Tests for the prompt-style rules of the Argus-prompted video model."""

import gzip
import hashlib
import json

import pytest

from optimist_core import prompt_style
from scripts import build_argus_step_vocabulary as builder

_VERBS = ("grasp", "release", "lift", "approach", "wait", "remain", "carry", "withdraw", "draw", "rotate")
_VOCABULARY = prompt_style.StepVocabulary(
    verb_counts={verb: 1000 - 10 * index for index, verb in enumerate(_VERBS)},
    verb_min_count=20,
    word_counts=dict.fromkeys(("grasp", "release", "bottle", "cup", "the", "by", "its", "narrow", "neck"), 50),
    min_word_count=3,
    sources={},
    few_shot_episodes=(),
)
_NO_SKIPS: tuple[str, ...] = ()


def _arm_prefixed_text(text: str, arm: str) -> str:
    """The rule of the training tables' `arm_prefixed_text`: lead a step with its arm unless the arm is unknown or the
    text already names its arms."""
    if not arm or text.startswith(("left arm:", "right arm:", "both arms:")):
        return text
    return f"{'both arms' if arm == 'both' else f'{arm} arm'}: {text}"


def _step_categories(step: str, skip_prompts: tuple[str, ...] = _NO_SKIPS) -> set[str]:
    problems = prompt_style.lint_latent_step(step, skip_prompts=skip_prompts, vocabulary=_VOCABULARY)
    return {prompt_style.problem_category(problem) for problem in problems}


class _WordTokenizer:
    """Counts each whitespace-separated word as one token, plus two special tokens."""

    def count_tokens(self, prompt: str) -> int:
        return len(prompt.strip().split()) + 2


# =============================================================================
# Rule A: latent steps
# =============================================================================


@pytest.mark.parametrize(
    "step",
    [
        "left arm: grasp overlapping packets (green glove packet and smaller packets)",
        "right arm: release first chopstick (chopsticks)",
        "right arm: grasp white cable section",
        "right arm: Draw scoop through beans (soybeans)",
        "both arms: wait at starting positions",
        "both arms: remain stationary",
        (
            "left arm: release phone to right gripper (blue smartphone); "
            "right arm: lift and rotate phone upright (blue smartphone)"
        ),
        "left arm: wait above left utensil pile; right arm: grasp spoon (right-side spoon 4)",
        "left arm: grasp bottle, lift it",
        "right arm: grasp the bottle by its narrow neck (water bottle)",
    ],
)
def test_latent_step_in_training_style_passes(step: str) -> None:
    assert prompt_style.lint_latent_step(step, skip_prompts=_NO_SKIPS, vocabulary=_VOCABULARY) == []


@pytest.mark.parametrize(
    ("text", "arm"),
    [
        ("grasp cup (white cup)", "left"),
        ("approach bottle", "right"),
        ("remain stationary", "both"),
        ("left arm: wait above pile; right arm: grasp spoon", "both"),
        ("right arm: carry cup", "right"),
    ],
)
def test_latent_step_accepts_what_the_training_tables_produce(text: str, arm: str) -> None:
    step = _arm_prefixed_text(text, arm)

    assert prompt_style.lint_latent_step(step, skip_prompts=_NO_SKIPS, vocabulary=_VOCABULARY) == []


def test_text_with_unknown_arm_is_not_a_latent_step() -> None:
    step = _arm_prefixed_text("grasp cup (white cup)", "")

    assert _step_categories(step) == {"arm prefix"}


def test_already_prefixed_compound_is_kept_verbatim_and_passes() -> None:
    text = "left arm: wait above pile; right arm: grasp spoon (spoon)"

    assert _arm_prefixed_text(text, "both") == text
    assert prompt_style.lint_latent_step(text, skip_prompts=_NO_SKIPS, vocabulary=_VOCABULARY) == []


@pytest.mark.parametrize(
    ("step", "category"),
    [
        ("grasp bottle (water bottle)", "arm prefix"),
        ("Left arm: grasp bottle", "arm prefix"),
        ("both arm: grasp bottle", "arm prefix"),
        ("right arm: grasp cup; left arm: release cup", "arm prefix"),
        ("left arm: grasp cup; left arm: release cup", "arm prefix"),
        ("both arms: grasp cup; right arm: release cup", "arm prefix"),
        (" left arm: grasp bottle", "whitespace"),
        ("left arm: grasp bottle ", "whitespace"),
        ("left arm: grasp bottle.", "final period"),
        ("left arm: grasp bottle, lift it, move away", "commas"),
        ("left arm: sip water (bottle)", "verb"),
        ("left arm: the bottle", "verb"),
        ("left arm: grasp (cup) handle", "arm phrase shape"),
        ("left arm: grasp bottle (water (blue) bottle)", "arm phrase shape"),
        ("left arm: grasp bottle: now", "arm phrase shape"),
        ("left arm: ", "arm phrase shape"),
        ("right arm: grasp the bottle by its narrow neck now (water bottle)", "arm phrase length"),
    ],
)
def test_latent_step_out_of_style_is_rejected(step: str, category: str) -> None:
    assert category in _step_categories(step)


def test_arm_phrase_length_ignores_the_parenthetical() -> None:
    long_object = " ".join(["tall"] * 12)
    step = f"left arm: grasp bottle ({long_object})"

    assert _step_categories(step) == set()


def test_step_over_the_word_budget_is_rejected() -> None:
    long_object = " ".join(["tall"] * 12)
    step = f"left arm: grasp bottle ({long_object}); right arm: release cup ({long_object})"

    assert _step_categories(step) == {"step length"}


def test_step_in_the_skip_list_is_rejected() -> None:
    step = "left arm: grasp bottle"

    assert _step_categories(step, skip_prompts=(step,)) == {"skipped text"}
    assert _step_categories(step, skip_prompts=("End", "")) == set()


def test_each_violation_names_its_category() -> None:
    problems = prompt_style.lint_latent_step(
        "left arm: sip water, drink it, spill it.", skip_prompts=_NO_SKIPS, vocabulary=_VOCABULARY
    )

    assert sorted(prompt_style.problem_category(problem) for problem in problems) == [
        "commas",
        "final period",
        "verb",
    ]


def test_arm_phrases_strip_prefixes() -> None:
    assert prompt_style.arm_phrases("left arm: grasp cup (cup); right arm: wait") == ("grasp cup (cup)", "wait")
    assert prompt_style.arm_phrases("both arms: lower shirt") == ("lower shirt",)
    assert prompt_style.arm_phrases("grasp cup") == ("grasp cup",)


def test_phrase_words_skip_the_trailing_object_and_lowercase() -> None:
    assert prompt_style.phrase_words("Grasp the cup's rim (Blue Cup)") == ["grasp", "the", "cup's", "rim"]
    assert prompt_style.first_word("Grasp the cup") == "grasp"
    assert prompt_style.first_word("") == ""


# =============================================================================
# Rule C: episode prompts
# =============================================================================


@pytest.mark.parametrize(
    "prompt",
    [
        "Pick up the light blue shirt and fold it neatly.",
        "Place trash in bin, load cups, bowls, plates, and utensils into dishwasher rack.",
        "Pick up the bottle with the left arm and hand it to the right arm.",
        "Pick up blocks one by one and arrange them in a line.",
    ],
)
def test_episode_prompt_in_house_style_passes(prompt: str) -> None:
    assert prompt_style.lint_episode_prompt(prompt) == []


@pytest.mark.parametrize(
    ("prompt", "category"),
    [
        ("Pick up the bottle with the left arm", "episode prompt shape"),
        ("pick up the bottle with the left arm.", "episode prompt shape"),
        ("Pick up the cup.\nThen place it down.", "episode prompt shape"),
        ("Pick up the cup. ", "episode prompt shape"),
        ("Fold shirt.", "episode prompt length"),
        (" ".join(["Fold"] + ["shirt"] * 28) + ".", "episode prompt length"),
        ("", "episode prompt shape"),
    ],
)
def test_episode_prompt_out_of_style_is_rejected(prompt: str, category: str) -> None:
    problems = prompt_style.lint_episode_prompt(prompt)

    assert category in {prompt_style.problem_category(problem) for problem in problems}


def test_episode_prompt_word_bounds_are_inclusive() -> None:
    assert prompt_style.lint_episode_prompt("Pick the cup up.") == []
    assert prompt_style.lint_episode_prompt(" ".join(["Fold"] + ["shirt"] * 27) + ".") == []


# =============================================================================
# Rare words
# =============================================================================


# =============================================================================
# Text buffer
# =============================================================================


def test_token_budget_gives_each_distinct_step_a_slot_and_its_rows() -> None:
    budget = prompt_style.token_budget(
        "Pick up the bottle.",
        ["left arm: grasp bottle", "left arm: grasp bottle", "right arm: wait", "both arms: remain stationary"],
        _WordTokenizer(),
    )

    assert budget == prompt_style.TokenBudget(rows=(4 + 2) + (4 + 2) + (3 + 2) + (4 + 2), slots=4)


def test_token_budget_shares_slot_zero_with_a_step_that_normalizes_to_the_episode_prompt() -> None:
    budget = prompt_style.token_budget("Pick up the bottle.", ["pick up the bottle"], _WordTokenizer())

    assert budget == prompt_style.TokenBudget(rows=4 + 2, slots=1)


def test_token_budget_counts_steps_distinct_after_normalization_once() -> None:
    budget = prompt_style.token_budget(
        "Pick up the bottle.", ["left arm: grasp bottle", "Left arm: GRASP bottle!"], _WordTokenizer()
    )

    assert budget.slots == 2


def test_token_budget_within_the_buffer_has_no_problems() -> None:
    problems = prompt_style.lint_token_budget(
        "Pick up the bottle.", ["left arm: grasp bottle", "right arm: wait"], _WordTokenizer()
    )

    assert problems == []


def test_token_budget_over_the_rows_is_reported() -> None:
    steps = [f"left arm: grasp {'bottle ' * 30}{index}" for index in range(4)]

    problems = prompt_style.lint_token_budget("Pick up the bottle.", steps, _WordTokenizer(), max_rows=128)

    assert [prompt_style.problem_category(problem) for problem in problems] == ["text rows"]


def test_token_budget_over_the_slots_is_reported() -> None:
    steps = [f"left arm: grasp cup {index}" for index in range(5)]

    problems = prompt_style.lint_token_budget("Pick up the bottle.", steps, _WordTokenizer(), max_slots=5)

    assert [prompt_style.problem_category(problem) for problem in problems] == ["text slots"]


def test_token_budget_of_four_distinct_steps_fits_the_training_buffer() -> None:
    steps = [f"left arm: grasp cup {index}" for index in range(4)]

    assert prompt_style.lint_token_budget("Pick up the bottle.", steps, _WordTokenizer()) == []


# =============================================================================
# Vocabulary asset
# =============================================================================


def test_packaged_vocabulary_asset_is_small_and_consistent() -> None:
    vocabulary = prompt_style.load_step_vocabulary()

    assert prompt_style.STEP_VOCABULARY_PATH.stat().st_size <= 300_000
    assert {"grasp", "release", "approach", "lift"} <= set(vocabulary.verb_counts)
    verb_counts = list(vocabulary.verb_counts.values())
    assert verb_counts == sorted(verb_counts, reverse=True)
    assert min(verb_counts) >= vocabulary.verb_min_count
    assert min(vocabulary.word_counts.values()) >= vocabulary.min_word_count
    assert vocabulary.min_word_count <= prompt_style.DEFAULT_MIN_WORD_COUNT


def test_packaged_vocabulary_records_where_its_counts_came_from() -> None:
    sources = prompt_style.load_step_vocabulary().sources

    assert "molmo_yam" in sources
    assert sources["molmo_yam"]["object"].endswith("/molmo_yam.npz")
    assert len(sources["molmo_yam"]["episode_fps"]) == 1


def test_packaged_vocabulary_holds_three_handovers_and_a_single_arm_episode() -> None:
    episodes = prompt_style.load_step_vocabulary().few_shot_episodes

    assert [episode.kind for episode in episodes] == ["handover", "handover", "handover", "single_arm"]
    for episode in episodes:
        assert episode.steps
        assert episode.source
        for start_s, end_s, _ in episode.steps:
            assert 0.0 <= start_s < end_s


# =============================================================================
# Argus v1 steps (read by the video model) and the ABC subtask sentence (read by its experts)
# =============================================================================


def _v1_categories(step: str, skip_prompts: tuple[str, ...] = _NO_SKIPS) -> set[str]:
    problems = prompt_style.lint_latent_step(
        step, skip_prompts=skip_prompts, vocabulary=_VOCABULARY, style=prompt_style.ARGUS_V1_STYLE
    )
    return {prompt_style.problem_category(problem) for problem in problems}


def _words(num_words: int) -> str:
    return " ".join(["tall"] * num_words)


@pytest.mark.parametrize(
    "step",
    [
        "grasp bottle",
        "grasp bottle (water bottle)",
        "Grasp glass mug",
        "Lift and present glass mug",
        "release plate and withdraw (second floral square plate)",
        "withdraw",
        "left arm: Release glass mug; right arm: Carry tumbler (third smooth-sided tumbler)",
        "left arm: wait clear of tray; right arm: release",
        "approach and grasp blue-gray mug",
        "grasp bottle, lift it",
    ],
)
def test_a_v1_step_in_the_training_tables_style_passes(step: str) -> None:
    assert _v1_categories(step) == set()


@pytest.mark.parametrize(
    ("step", "category"),
    [
        ("both arms: wait at starting positions", "arm prefix"),
        ("left arm: grasp cup", "arm prefix"),
        ("right arm: grasp cup", "arm prefix"),
        ("Left Arm: grasp cup", "arm prefix"),
        ("right arm: grasp cup; left arm: release cup", "arm prefix"),
        ("left arm: grasp cup; both arms: release cup", "arm prefix"),
        ("left arm: grasp cup; right arm: release cup; right arm: wait", "arm phrase shape"),
        ("grasp cup; release cup", "arm phrase shape"),
        ("grasp cup; right arm: release cup", "arm phrase shape"),
        ("left arm grasp cup; right arm: release cup", "arm phrase shape"),
        ("grasp cup.", "final period"),
        ("left arm: grasp cup; right arm: release cup (cup).", "arm phrase shape"),
        ("grasp (cup) handle", "arm phrase shape"),
        ("grasp bottle (water (blue) bottle)", "arm phrase shape"),
        ("grasp bottle (water) (blue)", "arm phrase shape"),
        ("grasp bottle: now", "arm phrase shape"),
        ("sip water (bottle)", "verb"),
        ("the bottle", "verb"),
        (" grasp bottle", "whitespace"),
        ("grasp bottle ", "whitespace"),
        ("", "arm phrase shape"),
    ],
)
def test_a_v1_step_out_of_style_is_rejected(step: str, category: str) -> None:
    assert category in _v1_categories(step)


def test_a_v1_step_is_checked_in_lowercase_against_the_verb_lexicon() -> None:
    assert _v1_categories("GRASP cup") == set()
    assert _v1_categories("Sip cup") == {"verb"}


def test_a_v1_phrase_may_have_nine_words_outside_its_parenthetical_and_no_more() -> None:
    nine = f"grasp {_words(8)} (a very long parenthetical that names an object of any length at all)"
    ten = f"grasp {_words(9)}"

    assert _v1_categories(nine) == set()
    assert _v1_categories(ten) == {"arm phrase length"}
    assert prompt_style.MAX_V1_PHRASE_WORDS == 9


def test_a_v1_step_may_have_fourteen_words_outside_its_parentheticals_and_no_more() -> None:
    fourteen = f"left arm: grasp {_words(6)} (cup); right arm: release {_words(6)} (cup)"
    fifteen = f"left arm: grasp {_words(6)} (cup); right arm: release {_words(7)} (cup)"

    assert _v1_categories(fourteen) == set()
    assert _v1_categories(fifteen) == {"step length"}
    assert prompt_style.MAX_V1_STEP_WORDS == 14


def test_a_v1_step_in_the_skip_list_is_rejected() -> None:
    assert _v1_categories("grasp cup", skip_prompts=("grasp cup",)) == {"skipped text"}
    assert _v1_categories("grasp cup", skip_prompts=("End", "")) == set()


def test_the_default_step_style_still_demands_an_arm_prefix_and_v1_forbids_one() -> None:
    assert _step_categories("grasp cup") == {"arm prefix"}
    assert prompt_style.lint_latent_step("left arm: grasp cup", skip_prompts=_NO_SKIPS, vocabulary=_VOCABULARY) == []
    assert _v1_categories("left arm: grasp cup") == {"arm prefix"}


def test_each_v1_violation_names_its_category() -> None:
    problems = prompt_style.lint_latent_step(
        "sip water.", skip_prompts=_NO_SKIPS, vocabulary=_VOCABULARY, style=prompt_style.ARGUS_V1_STYLE
    )

    assert sorted(prompt_style.problem_category(problem) for problem in problems) == ["final period", "verb"]


@pytest.mark.parametrize(
    "sentence",
    [
        "Pass the cup from the left arm to the right arm.",
        "Place the cup upside down on the dish rack.",
        "Grab a glass with a robot arm.",
        "Pick up the bottle with the right arm and hand it over to the left arm.",
    ],
)
def test_a_subtask_sentence_in_the_house_style_passes(sentence: str) -> None:
    assert prompt_style.lint_subtask_sentence(sentence) == []


@pytest.mark.parametrize(
    ("sentence", "category"),
    [
        ("pass the cup from the left arm to the right arm.", "subtask sentence shape"),
        ("Pass the cup from the left arm to the right arm", "subtask sentence shape"),
        ("Pass the cup.", "subtask sentence length"),
        (f"Pass {_words(28)}.", "subtask sentence length"),
        ("Adjust.", "subtask sentence shape"),
        ("Pass the cup.\nPlace the cup.", "subtask sentence shape"),
    ],
)
def test_a_subtask_sentence_out_of_style_is_rejected(sentence: str, category: str) -> None:
    categories = {prompt_style.problem_category(problem) for problem in prompt_style.lint_subtask_sentence(sentence)}

    assert category in categories


@pytest.mark.parametrize("label", ["mistake", "Adjust.", "RESET BOTH ARMS.", "reset both grippers", " Mistake "])
def test_an_annotation_label_is_not_a_subtask_sentence(label: str) -> None:
    categories = {prompt_style.problem_category(problem) for problem in prompt_style.lint_subtask_sentence(label)}

    assert "subtask label" in categories


def test_the_instructions_the_experts_never_trained_on_are_refused_whatever_their_case() -> None:
    refused = ("Wipe the table with the left arm.",)

    problems = prompt_style.lint_subtask_sentence("wipe the table with the left arm.", refused_prompts=refused)

    assert "subtask label" in {prompt_style.problem_category(problem) for problem in problems}
    assert prompt_style.lint_subtask_sentence("Wipe the table with the right arm.", refused_prompts=refused) == []


def test_an_episode_prompt_is_still_reported_as_an_episode_prompt() -> None:
    problems = prompt_style.lint_episode_prompt("move it")

    assert {prompt_style.problem_category(problem) for problem in problems} == {
        "episode prompt shape",
        "episode prompt length",
    }


def test_the_annotation_labels_are_the_trainings() -> None:
    from optimist_data import abc_lerobot_dataset

    assert prompt_style.ABC_META_SUBTASK_LABELS == abc_lerobot_dataset.ABC_META_SUBTASK_LABELS


def test_a_step_that_equals_the_sentence_once_normalized_collides_with_its_slot() -> None:
    sentence = "Place the cup in the bin."

    problems = prompt_style.lint_sentence_collisions(
        sentence, ["place the cup in the bin", "PLACE the cup, in the bin!", "grasp cup", "place the cup in the bin"]
    )

    assert [prompt_style.problem_category(problem) for problem in problems] == ["slot collision", "slot collision"]
    assert prompt_style.lint_sentence_collisions(sentence, ["grasp cup", "place the cup"]) == []


# =============================================================================
# The Now/Next style
# =============================================================================


class _CharacterTokenizer:
    def count_tokens(self, prompt: str) -> int:
        return len(prompt)


def _categories(problems: list[str]) -> list[str]:
    return [prompt_style.problem_category(problem) for problem in problems]


@pytest.mark.parametrize(
    ("now", "next_step", "expected"),
    [
        ("reach.", "grasp", "Now: reach. Next: grasp."),
        ("grasp", "lift.", "Now: grasp. Next: lift."),
        ("lift", None, "Now: lift."),
        ("a..", None, "Now: a."),
        (
            "Spread the red T-shirt flat on the table with both hands.",
            "place the plastic bottle in the bin with the right hand.",
            "Now: Spread the red T-shirt flat on the table with both hands. "
            "Next: place the plastic bottle in the bin with the right hand.",
        ),
    ],
)
def test_the_now_next_text_drops_each_steps_final_periods_and_keeps_its_case(
    now: str, next_step: str | None, expected: str
) -> None:
    assert prompt_style.now_next_prompt(now, next_step) == expected


def test_a_flora_step_is_a_sentence_of_at_most_250_characters_that_names_no_arm_with_a_prefix() -> None:
    assert prompt_style.lint_flora_step("place the plastic bottle in the bin with the right hand.") == []
    assert prompt_style.lint_flora_step("pick up the cup with the left arm, then pass it on.") == []
    assert prompt_style.lint_flora_step("x" * prompt_style.MAX_FLORA_STEP_CHARACTERS) == []
    assert prompt_style.MAX_FLORA_STEP_CHARACTERS == 250

    for blank in ("", "   ", "..", " . "):
        assert _categories(prompt_style.lint_flora_step(blank)) == ["step empty"], blank
    assert _categories(prompt_style.lint_flora_step("x" * 251)) == ["step length"]
    for prefixed in ("left arm: grasp the cup.", "Right Arm: grasp the cup", "lift the cup; both arms: lower it"):
        assert _categories(prompt_style.lint_flora_step(prefixed)) == ["arm prefix"], prefixed
    assert _categories(prompt_style.lint_flora_step("left arm: " + "x" * 300)) == ["step length", "arm prefix"]


def test_a_flora_step_problem_says_which_of_the_two_steps_it_is_about() -> None:
    (problem,) = prompt_style.lint_flora_step("x" * 251, name="next")

    assert "the next step" in problem


def test_the_now_next_text_must_pass_the_step_rules_and_fit_the_text_buffer() -> None:
    now, next_step = "grasp the cup with the right hand.", "lift it off the table."
    fits = "a" * 50
    overflows = "a" * 60

    assert prompt_style.lint_now_next(now, next_step, _WordTokenizer()) == []
    assert prompt_style.lint_now_next(now, None, _WordTokenizer()) == []
    assert prompt_style.lint_now_next(fits, fits, _CharacterTokenizer()) == []
    assert _categories(prompt_style.lint_now_next(overflows, overflows, _CharacterTokenizer())) == ["text rows"]
    assert _categories(prompt_style.lint_now_next("left arm: " + now, "", _WordTokenizer())) == [
        "arm prefix",
        "step empty",
    ]


def test_a_now_next_text_takes_one_slot_of_the_text_buffer() -> None:
    assert prompt_style.lint_now_next("a", "b", _CharacterTokenizer(), max_slots=1) == []
    assert _categories(prompt_style.lint_now_next("a", "b", _CharacterTokenizer(), max_slots=0)) == ["text slots"]


def test_rule_a_is_not_applied_to_flora_steps() -> None:
    with pytest.raises(ValueError, match="lint_flora_step"):
        prompt_style.lint_latent_step("place the cup in the bin.", skip_prompts=_NO_SKIPS, style="flora_v2")


# =============================================================================
# The argus_v1 section of the vocabulary asset and the builder that adds it
# =============================================================================

# The SHA-256 of the asset's JSON text before its `styles` section was added: every other key must stay as it was.
_ASSET_KEYS_BEFORE_STYLES_SHA256 = "9c832bd5c9450ed7ea6aa5c08548c4c906b16634ecd03c71fb3feaee932fb32e"


def _asset_json() -> dict:
    with gzip.open(prompt_style.STEP_VOCABULARY_PATH, "rt", encoding="utf-8") as file:
        return json.load(file)


def test_the_asset_keeps_every_key_it_had_before_the_style_section_exactly() -> None:
    existing = {key: value for key, value in _asset_json().items() if key != "styles"}

    digest = hashlib.sha256(json.dumps(existing, separators=(",", ":")).encode("utf-8")).hexdigest()

    assert digest == _ASSET_KEYS_BEFORE_STYLES_SHA256
    assert existing["format_version"] == prompt_style.STEP_VOCABULARY_FORMAT_VERSION == 1


def test_the_packaged_v1_bounds_agree_with_the_lint_and_the_tables_they_came_from() -> None:
    bounds = prompt_style.load_step_vocabulary().style(prompt_style.ARGUS_V1_STYLE).bounds

    assert bounds["lint"] == {
        "max_phrase_words": prompt_style.MAX_V1_PHRASE_WORDS,
        "warn_phrase_words": prompt_style.WARN_V1_PHRASE_WORDS,
        "max_step_words": prompt_style.MAX_V1_STEP_WORDS,
    }
    assert set(bounds["tables"]) == {"molmo_yam", "agibot_world", "abc"}
    for name, table in bounds["tables"].items():
        assert not any(table["forbidden_step_counts"].values()), name
        assert table["episode_fps"] == [30.0], name
        assert table["phrase_words_cdf"][str(prompt_style.MAX_V1_PHRASE_WORDS)] >= 0.999, name
        assert table["step_words_cdf"][str(prompt_style.MAX_V1_STEP_WORDS)] >= 0.99, name
        assert table["phrase_words_excl_parenthetical"]["p99"] <= prompt_style.WARN_V1_PHRASE_WORDS, name
        assert table["phrase_words_excl_parenthetical"]["p99.9"] <= prompt_style.MAX_V1_PHRASE_WORDS, name


def test_the_packaged_subtask_lexicon_and_statistics_describe_the_experts_prompts() -> None:
    style = prompt_style.load_step_vocabulary().style(prompt_style.ARGUS_V1_STYLE)

    assert min(style.subtask_word_counts.values()) >= style.subtask_min_word_count
    assert {"pass", "the", "left", "arm", "cup"} <= set(style.subtask_word_counts)
    assert style.subtask_min_word_count <= prompt_style.DEFAULT_MIN_WORD_COUNT
    assert style.subtask_stats["subtask_words_raw_non_meta"]["p99"] <= prompt_style.MAX_EPISODE_PROMPT_WORDS


def _table_stats(**count_overrides) -> tuple[dict, dict]:
    """The two summaries of a v1 step table that `v1_bounds` reads, for a table that meets every bound."""
    steps = {
        "num_steps": 1000,
        "fps_values": {"30.0": 10},
        "count": {"unprefixed": 700, "compound_native": 300, **count_overrides},
        "share": {"unprefixed": 0.7, "compound_native": 0.3},
        "phrase_words": dict.fromkeys(("p50", "p90", "p95", "p99", "p99.9", "p100"), 4.0),
        "step_words_excl_prefix_and_paren": dict.fromkeys(("p50", "p90", "p95", "p99", "p99.9", "p100"), 6.0),
    }
    phrases = {
        "num_phrases": 1300,
        "phrase_words_excl_paren_cdf": {"9": 0.9999},
        "step_words_excl_paren_cdf": {"14": 0.9995},
        "first_word_coverage_topK": {"205": 0.999},
    }
    return steps, phrases


def _all_tables(**count_overrides) -> tuple[dict, dict]:
    stats = {table: _table_stats(**count_overrides) for table in builder.V1_TABLES}
    return {table: steps for table, (steps, _) in stats.items()}, {
        table: phrases for table, (_, phrases) in stats.items()
    }


def test_the_v1_bounds_record_the_lint_and_each_tables_statistics() -> None:
    bounds = builder.v1_bounds(*_all_tables())

    assert bounds["lint"] == {"max_phrase_words": 9, "warn_phrase_words": 7, "max_step_words": 14}
    assert set(bounds["tables"]) == set(builder.V1_TABLES)
    abc = bounds["tables"]["abc"]
    assert abc["object"] == f"{builder.V1_SOURCE_URI_PREFIX}/abc.npz"
    assert abc["forbidden_step_counts"] == dict.fromkeys(builder._FORBIDDEN_V1_STEP_COUNTS, 0)
    assert abc["share_native_compound"] == 0.3


@pytest.mark.parametrize("pattern", ["both_arms", "single_arm_prefix", "compound_reversed", "final_period"])
def test_a_v1_table_with_a_step_the_lint_forbids_is_refused(pattern: str) -> None:
    with pytest.raises(ValueError, match="steps the lint forbids"):
        builder.v1_bounds(*_all_tables(**{pattern: 3}))


def test_a_v1_table_at_another_frame_rate_or_beyond_the_word_bounds_is_refused() -> None:
    steps, phrases = _all_tables()
    steps["abc"] = {**steps["abc"], "fps_values": {"24.0": 10}}
    with pytest.raises(ValueError, match=r"not 30\.0 fps"):
        builder.v1_bounds(steps, phrases)

    steps, phrases = _all_tables()
    phrases["abc"] = {**phrases["abc"], "phrase_words_excl_paren_cdf": {"9": 0.99}}
    with pytest.raises(ValueError, match="within 9 words"):
        builder.v1_bounds(steps, phrases)

    steps, phrases = _all_tables()
    phrases["molmo_yam"] = {**phrases["molmo_yam"], "step_words_excl_paren_cdf": {"14": 0.9}}
    with pytest.raises(ValueError, match="steps within 14"):
        builder.v1_bounds(steps, phrases)


def test_the_v1_bounds_need_every_table_in_both_summaries() -> None:
    steps, phrases = _all_tables()
    del phrases["abc"]

    with pytest.raises(ValueError, match="both must cover"):
        builder.v1_bounds(steps, phrases)


def test_the_subtask_lexicon_counts_the_variants_that_hold_a_word_once_each() -> None:
    variants = {
        "a": ["Pass the cup. Pass it.", "Please pass the cup."],
        "b": ["Grab the Cup's handle."],
    }

    counts, num_variants = builder.subtask_word_counts(variants, min_count=2)

    assert num_variants == 3
    assert counts == {"pass": 2, "the": 3, "cup": 2}
    assert list(counts) == ["the", "cup", "pass"]


def _candidate(**overrides) -> dict:
    subtask_fields = {"all_variants": ["x"], "num_variants": 1, "is_handover": False}
    candidate = {
        "episode_index": 7,
        "fps": 30.0,
        "episode_task": "load the cups",
        "category": "handover",
        "handover_object": "cup",
        "handover_direction": "left_to_right",
        "window_has_bottle": False,
        "subtasks": [
            {
                **subtask_fields,
                "start_s": 1.0,
                "end_s": 3.0,
                "raw_action_text": "Grab a cup with the left arm",
                "house_style_canonical": "Grab a cup with the left arm.",
                "v1_steps": [
                    {"start_s": 0.5, "end_s": 1.5, "text": "approach cup (cup)", "crosses_subtask_boundary": True},
                    {"start_s": 1.5, "end_s": 3.5, "text": "grasp cup (cup)", "crosses_subtask_boundary": True},
                ],
            },
            {
                **subtask_fields,
                "start_s": 3.0,
                "end_s": 5.0,
                "raw_action_text": "Pass the cup from the left arm to the right",
                "house_style_canonical": "Pass the cup from the left arm to the right arm.",
                "v1_steps": [
                    {"start_s": 1.5, "end_s": 3.5, "text": "grasp cup (cup)", "crosses_subtask_boundary": True},
                    {
                        "start_s": 3.5,
                        "end_s": 5.0,
                        "text": "left arm: release cup; right arm: grasp cup",
                        "crosses_subtask_boundary": False,
                    },
                ],
            },
        ],
    }
    return {**candidate, **overrides}


def _with_step(candidate: dict, text: str) -> dict:
    subtask = {**candidate["subtasks"][0], "v1_steps": [{"start_s": 0.5, "end_s": 1.5, "text": text}]}
    return {**candidate, "subtasks": [subtask, *candidate["subtasks"][1:]]}


def _with_sentence(candidate: dict, sentence: str) -> dict:
    subtask = {**candidate["subtasks"][0], "house_style_canonical": sentence}
    return {**candidate, "subtasks": [subtask, *candidate["subtasks"][1:]]}


def test_a_few_shot_candidate_is_a_handover_of_a_named_object_in_the_style_the_lints_accept() -> None:
    assert builder.is_few_shot_candidate(_candidate(), _VOCABULARY)


@pytest.mark.parametrize(
    "disqualified",
    [
        _candidate(category="single_arm_pick_place"),
        _candidate(handover_object=None),
        _candidate(window_has_bottle=True),
        _candidate(fps=24.0),
        _with_step(_candidate(), "both arms: grasp cup"),
        _with_step(_candidate(), "sip cup (cup)"),
        _with_step(_candidate(), "grasp cup (cup)."),
        {
            **_candidate(),
            "subtasks": [
                {**_candidate()["subtasks"][0], "v1_steps": [{"start_s": 2.0, "end_s": 1.0, "text": "grasp cup"}]}
            ],
        },
        _with_sentence(_candidate(), "grab a cup with the left arm."),
        _with_sentence(_candidate(), "mistake"),
    ],
    ids=[
        "single-arm",
        "no-object",
        "bottle",
        "fps",
        "both-arms",
        "verb",
        "period",
        "time-order",
        "sentence-case",
        "meta-label",
    ],
)
def test_a_window_that_fails_a_condition_is_no_few_shot_example(disqualified: dict) -> None:
    assert not builder.is_few_shot_candidate(disqualified, _VOCABULARY)


def test_the_few_shot_windows_are_the_first_qualifying_candidates_in_the_extractions_order() -> None:
    candidates = [
        _candidate(episode_index=1, window_has_bottle=True),
        _candidate(episode_index=2),
        _candidate(episode_index=3, handover_object=None),
        _candidate(episode_index=4),
        _candidate(episode_index=5),
    ]

    chosen = builder.choose_few_shot_windows(candidates, _VOCABULARY, num_windows=2)

    assert [candidate["episode_index"] for candidate in chosen] == [2, 4]
    with pytest.raises(ValueError, match="Only 3 of 5 candidate windows qualify, need 4"):
        builder.choose_few_shot_windows(candidates, _VOCABULARY, num_windows=4)


def test_a_described_window_lists_each_step_that_overlaps_a_subtask_once_in_time_order() -> None:
    window = builder.describe_window(_candidate())

    assert window["steps"] == [
        [0.5, 1.5, "approach cup (cup)"],
        [1.5, 3.5, "grasp cup (cup)"],
        [3.5, 5.0, "left arm: release cup; right arm: grasp cup"],
    ]
    assert [subtask["sentence"] for subtask in window["subtasks"]] == [
        "Grab a cup with the left arm.",
        "Pass the cup from the left arm to the right arm.",
    ]
    assert window["subtasks"][0]["label"] == "Grab a cup with the left arm"
    assert (window["kind"], window["dataset"], window["episode_index"], window["task"]) == (
        "handover",
        "abc",
        7,
        "load the cups",
    )


def _written_asset(path) -> dict:
    builder.write_vocabulary_asset(
        path,
        verb_counts={"grasp": 100},
        word_counts={"cup": 9, "grasp": 8},
        min_word_count=3,
        verb_min_count=20,
        sources={"molmo_yam": {"episode_fps": [30.0]}},
        few_shot_episodes=[],
    )
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def test_adding_a_style_section_leaves_every_other_key_exactly_as_it_was(tmp_path) -> None:
    path = tmp_path / "asset.json.gz"
    before = _written_asset(path)
    with gzip.open(path, "rt", encoding="utf-8") as file:
        text_before = file.read()

    builder.add_style_section(path, "argus_v1", {"bounds": {"a": 1}})

    with gzip.open(path, "rt", encoding="utf-8") as file:
        text_after = file.read()
    after = json.loads(text_after)
    assert after.pop("styles") == {"argus_v1": {"bounds": {"a": 1}}}
    assert after == before
    assert text_after.startswith(text_before[:-1])
    assert list(json.loads(text_after))[-1] == "styles"


def test_adding_a_style_section_again_replaces_it_and_keeps_the_other_styles(tmp_path) -> None:
    path = tmp_path / "asset.json.gz"
    _written_asset(path)

    builder.add_style_section(path, "argus_v1", {"v": 1})
    builder.add_style_section(path, "other", {"v": 2})
    builder.add_style_section(path, "argus_v1", {"v": 3})

    with gzip.open(path, "rt", encoding="utf-8") as file:
        assert json.load(file)["styles"] == {"argus_v1": {"v": 3}, "other": {"v": 2}}


def test_adding_a_style_section_is_deterministic_and_a_pretty_printed_asset_is_not_rewritten(tmp_path) -> None:
    first, second = tmp_path / "first.json.gz", tmp_path / "second.json.gz"
    _written_asset(first)
    _written_asset(second)

    builder.add_style_section(first, "argus_v1", {"v": 1})
    builder.add_style_section(second, "argus_v1", {"v": 1})
    pretty = tmp_path / "pretty.json.gz"
    with gzip.open(pretty, "wt", encoding="utf-8") as file:
        json.dump({"format_version": 1}, file, indent=2)

    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(ValueError, match="does not re-serialize to itself"):
        builder.add_style_section(pretty, "argus_v1", {"v": 1})


def test_a_section_the_asset_cannot_hold_is_refused(tmp_path) -> None:
    path = tmp_path / "asset.json.gz"
    _written_asset(path)
    noise = {f"word{index}": index for index in range(builder.MAX_ASSET_BYTES)}

    with pytest.raises(ValueError, match="over 300000"):
        builder.add_style_section(path, "argus_v1", {"subtask_word_counts": noise})


def test_every_few_shot_step_is_a_rule_a_step_and_every_task_a_rule_c_prompt() -> None:
    vocabulary = prompt_style.load_step_vocabulary()

    assert len(vocabulary.few_shot_episodes) == 4
    for episode in vocabulary.few_shot_episodes:
        assert prompt_style.lint_episode_prompt(episode.task) == [], episode.source
        previous_end_s = 0.0
        for start_s, end_s, step in episode.steps:
            assert prompt_style.lint_latent_step(step, skip_prompts=(), vocabulary=vocabulary) == [], episode.source
            assert previous_end_s <= start_s < end_s
            previous_end_s = end_s
