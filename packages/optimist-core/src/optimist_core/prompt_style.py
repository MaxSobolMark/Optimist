"""Style rules for the text a dataset-balanced LTX video model reads, checked on the client before a request goes out.

The dataset-balanced video backbone and the L1 action expert on it train on two kinds of text, and a request that
carries text of any other style makes the model read something it never saw:

* The episode prompt is one house-style sentence ("Pick up the bottle with the left arm and pass it on."): the
  sample's prompt in slot 0, and the only prompt the action experts read. `lint_episode_prompt` is rule C.
* Every video latent reads an Argus play-by-play step, led by the arm that does it ("left arm: grasp bottle (water
  bottle)", "both arms: lower shirt", "left arm: ...; right arm: ..."). `lint_latent_step` is rule A: it accepts what
  `argus_step_tables.arm_prefixed_text` produces, bounded the way the MolmoYAM labels are, with the first word of
  every arm phrase a verb the training labels use. The verb lexicon and the word counts the rare-word check reads come
  from `argus_step_vocabulary.json.gz`, which `scripts/build_argus_step_vocabulary.py` builds from the training step
  tables.

The video model on Argus v1 steps and its UMI experts train on another pair (the `ABC_SUBTASK_V1_PROMPT_STYLE` of
`training/config/configs/serving.py`): the experts read the
sentence of the ABC subtask under way ("Pass the cup from the left arm to the right arm."), in the same house style as
an episode prompt but a few words shorter, and the video latents read Argus v1 steps, which name no arm unless the two
arms do different things (`lint_latent_step(style="argus_v1")`). `lint_subtask_sentence` is rule C for that sentence.

The video model and its action experts trained on a third kind (`NOW_NEXT_FLORA_V2`): one text per sample, read
by the experts and by every video latent alike, "Now: <step>. Next: <next step>." built from NVIDIA Flora v2 captions
(`now_next_prompt`, which the training loader calls too, so the two cannot drift). A Flora step is a full sentence, so
rule A does not apply to it: `lint_flora_step` bounds its length and refuses an arm prefix, and `lint_now_next` adds
the text buffer.

Exact membership in the training prompts is useless as a gate (712k distinct MolmoYAM steps), so rule A is structural.
`lint_token_budget` checks that the prompts of a request all fit the
text buffer the way training's `TokenizeLatentPrompts` packs them.

Every lint returns the list of its violations, empty when the text conforms, so callers decide whether a violation
stops a run. Each violation reads `<category>: <detail>` (`problem_category`). The module imports only the standard
library and `shared.prompt_text`, so the vocabulary builder can run where the training stack is not installed.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
import dataclasses
import functools
import gzip
import json
import pathlib
import re
from typing import Any, Literal, Protocol, runtime_checkable

import optimist_core.prompt_text as _prompt_text

STEP_VOCABULARY_PATH = pathlib.Path(__file__).with_name("argus_step_vocabulary.json.gz")
STEP_VOCABULARY_FORMAT_VERSION = 1

# Rule A bounds, the MolmoYAM labels' own: a phrase's median is 4 words and its 99th percentile 7; a whole step's 95th
# percentile is 18 words, and 24 covers 95-99% of every table the step lexicon is built from.
MAX_ARM_PHRASE_WORDS = 7
MAX_STEP_WORDS = 24
MAX_STEP_COMMAS = 1
# Rule A bounds of Argus v1 steps, those of the tables the Argus v1 video model trains on (the `argus_v1` section of the
# vocabulary asset records their statistics): a phrase's 99.9th percentile is 9 words outside its parenthetical, and
# 14 words cover 99.4-99.9% of the steps in MolmoYAM, AgiBot World and ABC, counting both phrases of a compound and no
# prefix or parenthetical. A phrase longer than `WARN_V1_PHRASE_WORDS` (the 99th percentile) is only warned about.
MAX_V1_PHRASE_WORDS = 9
WARN_V1_PHRASE_WORDS = 7
MAX_V1_STEP_WORDS = 14
# A Flora v2 step is one caption sentence of a few seconds of video. A longer one is refused, and two steps with their
# "Now:" and "Next:" labels must also fit the text buffer (`lint_now_next`).
MAX_FLORA_STEP_CHARACTERS = 250
# Rule C bounds, those of the 35 past evaluation episode prompts and the MolmoYAM annotations.
MIN_EPISODE_PROMPT_WORDS = 4
MAX_EPISODE_PROMPT_WORDS = 28
# A word seen in fewer training steps than this is rare. Also the smallest count the vocabulary asset stores.
DEFAULT_MIN_WORD_COUNT = 3
# A first word that starts at least this many MolmoYAM arm phrases is part of the verb lexicon.
VERB_LEXICON_MIN_COUNT = 20
# The text buffer the dataset-balanced video model and its L1 experts train with: `text_seq_len` rows shared by at
# most this many prompt slots.
TRAINING_TEXT_ROWS = 128
TRAINING_TEXT_SLOTS = 5
# The annotation labels of ABC that are not instructions (`abc_lerobot_dataset.ABC_META_SUBTASK_LABELS`, which a test
# keeps equal), compared in lowercase.
ABC_META_SUBTASK_LABELS = frozenset({"mistake", "adjust", "reset both arms", "reset both grippers"})

type StepStyle = Literal["argus_arm_prefixed", "argus_v1", "flora_v2"]
ARGUS_ARM_PREFIXED_STYLE: StepStyle = "argus_arm_prefixed"
ARGUS_V1_STYLE: StepStyle = "argus_v1"
FLORA_V2_STYLE: StepStyle = "flora_v2"
# What the video latents that find no usable frame read: the episode prompt, or the step at the current frame (see
# `text_embedding_lookup.leading_prompt_from_schedule`, whose rule the server applies).
type VideoLeadingRule = Literal["episode_prompt", "start_frame_step"]

ARM_PREFIXES = ("left arm", "right arm", "both arms")
# Prefix sequences of the segments of one step: a single arm, both arms, or the two arms doing different things.
ALLOWED_PREFIX_SEQUENCES = (("left arm",), ("right arm",), ("both arms",), ("left arm", "right arm"))

_ARM_PREFIX = re.compile(r"(left arm|right arm|both arms): ")
_SEGMENT_SEPARATOR = re.compile(r"; (?=(?:left arm|right arm|both arms): )")
# One arm's motion: starts with a letter or digit, holds no `;`, `:` or parentheses, and may end in an `(object)`.
_ARM_PHRASE = re.compile(r"[A-Za-z0-9][^;:()]*?(?: \([^()]+\))?")
# An Argus v1 step that names its arms: only the native compound, the left arm's phrase first.
_V1_COMPOUND = re.compile(r"left arm: (?P<left>.+); right arm: (?P<right>.+)")
_ANY_ARM_PREFIX = re.compile(r"(?:left arm|right arm|both arms):", re.IGNORECASE)
_TRAILING_PARENTHETICAL = re.compile(r"\s*\([^()]*\)$")
_EPISODE_PROMPT = re.compile(r"[A-Z].{6,}\.")
_WORD = re.compile(r"[a-z0-9']+")


@runtime_checkable
class TokenCounter(Protocol):
    """What `token_budget` needs of a tokenizer; `ltx_prompt_tokens.PromptTokenizer` provides it."""

    def count_tokens(self, prompt: str) -> int: ...


@dataclasses.dataclass(frozen=True)
class FewShotEpisode:
    """Consecutive steps of one real episode of the training tables: its prompt and each step with its start and end
    (seconds from the episode start). `source` names the episode, for tracing it back to the data."""

    kind: str
    task: str
    steps: tuple[tuple[float, float, str], ...]
    source: str


@dataclasses.dataclass(frozen=True)
class SubtaskExample:
    """One ABC subtask of a few-shot window: its span (seconds from the episode start), the annotator's `label`, the
    house-style `sentence` it is rewritten into for the experts and the other `variants` they trained on (the sentence
    among them)."""

    start_s: float
    end_s: float
    label: str
    sentence: str
    variants: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SubtaskWindow:
    """Consecutive subtasks of one real ABC episode, with the Argus v1 steps (start, end, text; seconds from the
    episode start) that cover them. A step may start before the first subtask or cross a subtask's end: the two are
    annotated apart. `source` names the episode, for tracing it back to the data."""

    kind: str
    task: str
    subtasks: tuple[SubtaskExample, ...]
    steps: tuple[tuple[float, float, str], ...]
    source: str


@dataclasses.dataclass(frozen=True)
class StyleVocabulary:
    """What the vocabulary asset records for one step style (see `StepVocabulary.style`).

    `bounds` are the statistics of the style's training tables, per table, that `lint_latent_step`'s bounds came from.
    `subtask_word_counts` maps each word seen in at least `subtask_min_word_count` of the experts' prompt variants (the
    sentences they trained on) to that count, and `subtask_stats` summarizes the ABC subtasks (words, seconds) the
    sentences were written for. `few_shot_windows` are real ABC windows, for showing a planner the style.
    """

    bounds: Mapping[str, Any]
    subtask_word_counts: Mapping[str, int]
    subtask_min_word_count: int
    subtask_stats: Mapping[str, Any]
    few_shot_windows: tuple[SubtaskWindow, ...]


@dataclasses.dataclass(frozen=True)
class StepVocabulary:
    """The first words and the words of the Argus steps the video model trained on, and example episodes of them.

    `verb_counts` maps every lexicon verb, most frequent first, to the number of MolmoYAM arm phrases it starts (at
    least `verb_min_count`).
    `word_counts` maps each word seen in at least `min_word_count` arm phrases (outside their parentheticals) of the
    source tables to that count; a word that is absent is rarer. `sources` records which tables the counts came from.
    `few_shot_episodes` are real MolmoYAM excerpts, for showing a planner the style.
    """

    verb_counts: Mapping[str, int]
    verb_min_count: int
    word_counts: Mapping[str, int]
    min_word_count: int
    sources: Mapping[str, Mapping[str, Any]]
    few_shot_episodes: tuple[FewShotEpisode, ...]
    styles: Mapping[str, StyleVocabulary] = dataclasses.field(default_factory=dict)

    def style(self, name: str) -> StyleVocabulary:
        if name not in self.styles:
            raise ValueError(f"The vocabulary has no section for the {name!r} style (it has {sorted(self.styles)}).")
        return self.styles[name]

    def has_verb(self, word: str) -> bool:
        return word.lower() in self.verb_counts


@functools.cache
def load_step_vocabulary(path: pathlib.Path = STEP_VOCABULARY_PATH) -> StepVocabulary:
    """The vocabulary asset `scripts/build_argus_step_vocabulary.py` wrote."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        asset = json.load(file)
    if asset["format_version"] != STEP_VOCABULARY_FORMAT_VERSION:
        raise ValueError(
            f"{path} has format {asset['format_version']}, expected {STEP_VOCABULARY_FORMAT_VERSION}; rebuild it with "
            "scripts/build_argus_step_vocabulary.py."
        )
    return StepVocabulary(
        verb_counts=asset["verb_counts"],
        verb_min_count=asset["verb_min_count"],
        word_counts=asset["word_counts"],
        min_word_count=asset["min_word_count"],
        sources=asset["sources"],
        few_shot_episodes=tuple(
            FewShotEpisode(
                kind=episode["kind"],
                task=episode["task"],
                steps=tuple((float(start), float(end), text) for start, end, text in episode["steps"]),
                source=f"{episode['repo_id']} episode {episode['episode_index']}",
            )
            for episode in asset["few_shot_episodes"]
        ),
        styles={name: _style_vocabulary(section) for name, section in asset.get("styles", {}).items()},
    )


def _style_vocabulary(section: Mapping[str, Any]) -> StyleVocabulary:
    return StyleVocabulary(
        bounds=section["bounds"],
        subtask_word_counts=section["subtask_word_counts"],
        subtask_min_word_count=section["subtask_min_word_count"],
        subtask_stats=section["subtask_stats"],
        few_shot_windows=tuple(
            SubtaskWindow(
                kind=window["kind"],
                task=window["task"],
                subtasks=tuple(
                    SubtaskExample(
                        start_s=float(subtask["start_s"]),
                        end_s=float(subtask["end_s"]),
                        label=subtask["label"],
                        sentence=subtask["sentence"],
                        variants=tuple(subtask["variants"]),
                    )
                    for subtask in window["subtasks"]
                ),
                steps=tuple((float(start), float(end), text) for start, end, text in window["steps"]),
                source=f"{window['dataset']} episode {window['episode_index']}",
            )
            for window in section["few_shot_windows"]
        ),
    )


# =============================================================================
# Reading steps
# =============================================================================


def arm_phrases(step: str) -> tuple[str, ...]:
    """The arm phrases of a step with their `left arm: ` style prefixes taken off; text with no prefix is one phrase."""
    phrases = []
    for segment in _SEGMENT_SEPARATOR.split(step):
        match = _ARM_PREFIX.match(segment)
        phrases.append(segment if match is None else segment[match.end() :])
    return tuple(phrases)


def phrase_words(phrase: str) -> list[str]:
    """The lowercase words of an arm phrase outside its trailing `(object)`, which names objects of any vocabulary."""
    return _WORD.findall(_TRAILING_PARENTHETICAL.sub("", phrase).lower())


def first_word(phrase: str) -> str:
    """The lowercase first whitespace-separated word of an arm phrase, or "" for a blank one."""
    words = phrase.split()
    return words[0].lower() if words else ""


# =============================================================================
# Rules
# =============================================================================


def problem_category(problem: str) -> str:
    """The category (`arm prefix`, `verb`, `step length`, ...) a lint violation starts with."""
    return problem.split(":", 1)[0]


def _lint_house_sentence(sentence: str, name: str) -> list[str]:
    problems = []
    if not _EPISODE_PROMPT.fullmatch(sentence):
        problems.append(
            f"{name} shape: {sentence!r} must be a single line starting with a capital letter, ending with a "
            "period and at least 8 characters long."
        )
    num_words = len(sentence.split())
    if not MIN_EPISODE_PROMPT_WORDS <= num_words <= MAX_EPISODE_PROMPT_WORDS:
        problems.append(
            f"{name} length: {num_words} words, but the training prompts have {MIN_EPISODE_PROMPT_WORDS} to "
            f"{MAX_EPISODE_PROMPT_WORDS}."
        )
    return problems


def lint_episode_prompt(prompt: str) -> list[str]:
    """Rule C: the violations of `prompt` as an episode prompt (one capitalized sentence with a final period)."""
    return _lint_house_sentence(prompt, "episode prompt")


def lint_subtask_sentence(sentence: str, *, refused_prompts: Collection[str] = ()) -> list[str]:
    """The violations of `sentence` as the prompt of the UMI experts, the sentence of the ABC subtask under way.

    It is rule C (a house-style sentence, which ABC's variants are), and not an annotation label that is no instruction
    (`ABC_META_SUBTASK_LABELS`, compared as a word sequence) nor one of `refused_prompts` (the instructions the experts
    never trained on; compared in lowercase, as the label is), which the server refuses as the request's prompt.
    """
    problems = _lint_house_sentence(sentence, "subtask sentence")
    words = " ".join(_WORD.findall(sentence.lower()))
    if words in ABC_META_SUBTASK_LABELS or sentence.strip().lower() in {
        refused.strip().lower() for refused in refused_prompts
    }:
        problems.append(
            f"subtask label: {sentence!r} is an annotation label or a skipped instruction, not a subtask the experts "
            "were trained to follow."
        )
    return problems


def _skip_and_whitespace_problems(step: str, skip_prompts: Collection[str]) -> list[str]:
    """The violations every step style shares at its ends: a skipped text and leading or trailing whitespace."""
    problems = []
    if step in skip_prompts:
        problems.append(f"skipped text: {step!r} is one of the texts training skips, so a latent would not read it.")
    if step != step.strip():
        problems.append(f"whitespace: {step!r} has leading or trailing whitespace.")
    return problems


def _arm_phrase_problems(phrase: str, *, max_words: int, vocabulary: StepVocabulary) -> tuple[list[str], int | None]:
    """The violations of one arm phrase every step style shares (its shape, its length over `max_words` and a first
    word that is not a verb of the training labels), and its word count outside its parenthetical, which is None for a
    phrase of the wrong shape."""
    if not _ARM_PHRASE.fullmatch(phrase):
        return [
            f"arm phrase shape: {phrase!r} must be plain words with at most one trailing '(object)' and no "
            "';' or ':' elsewhere."
        ], None
    problems = []
    num_words = len(_TRAILING_PARENTHETICAL.sub("", phrase).split())
    if num_words > max_words:
        problems.append(
            f"arm phrase length: {phrase!r} has {num_words} words outside its parenthetical, over {max_words}."
        )
    if not vocabulary.has_verb(first_word(phrase)):
        problems.append(f"verb: {phrase!r} does not start with a verb of the training labels.")
    return problems, num_words


def _final_period_problems(step: str) -> list[str]:
    """The violation of a step that ends with a period, which no training step does."""
    if step.endswith("."):
        return [f"final period: {step!r} ends with a period; training steps have none."]
    return []


def lint_latent_step(
    step: str,
    *,
    skip_prompts: Collection[str],
    vocabulary: StepVocabulary | None = None,
    style: StepStyle = ARGUS_ARM_PREFIXED_STYLE,
) -> list[str]:
    """Rule A: the violations of `step` as the prompt of a video latent.

    With the default `style`, a step is one arm's motion led by its arm ("left arm: grasp bottle (water bottle)"), both
    arms' ("both arms: ..."), or the two arms' different motions ("left arm: ...; right arm: ..."), exactly as
    `argus_step_tables.arm_prefixed_text` writes them. An arm phrase has at most `MAX_ARM_PHRASE_WORDS` words outside
    its trailing `(object)` and starts with a verb of the vocabulary's lexicon; the step has at most `MAX_STEP_WORDS`
    words and `MAX_STEP_COMMAS` comma and no final period. `skip_prompts` are the exact texts training never reads at
    a latent (the server's `skip_latent_prompts`). `"argus_v1"` is `lint_v1_step`; Flora v2 steps are not rule A's,
    they have `lint_flora_step`.
    """
    if style == FLORA_V2_STYLE:
        raise ValueError("Flora v2 steps are full sentences; check them with lint_flora_step, not rule A.")
    vocabulary = load_step_vocabulary() if vocabulary is None else vocabulary
    if style == ARGUS_V1_STYLE:
        return lint_v1_step(step, skip_prompts=skip_prompts, vocabulary=vocabulary)
    problems = _skip_and_whitespace_problems(step, skip_prompts)
    prefixes = []
    phrases = []
    for segment in _SEGMENT_SEPARATOR.split(step):
        match = _ARM_PREFIX.match(segment)
        if match is None:
            problems.append(f"arm prefix: {step!r} must start with 'left arm: ', 'right arm: ' or 'both arms: '.")
            return problems
        prefixes.append(match.group(1))
        phrases.append(segment[match.end() :])
    if tuple(prefixes) not in ALLOWED_PREFIX_SEQUENCES:
        problems.append(
            f"arm prefix: {step!r} names its arms as {', '.join(prefixes)}; expected one arm, 'both arms' or "
            "'left arm: ...; right arm: ...'."
        )
    for phrase in phrases:
        phrase_problems, _ = _arm_phrase_problems(phrase, max_words=MAX_ARM_PHRASE_WORDS, vocabulary=vocabulary)
        problems.extend(phrase_problems)
    num_words = len(step.split())
    if num_words > MAX_STEP_WORDS:
        problems.append(f"step length: {step!r} has {num_words} words, over {MAX_STEP_WORDS}.")
    if step.count(",") > MAX_STEP_COMMAS:
        problems.append(f"commas: {step!r} has more than {MAX_STEP_COMMAS} comma.")
    return [*problems, *_final_period_problems(step)]


def now_next_prompt(now: str, next_step: str | None) -> str:
    """The text the video model and its action experts read for a frame working toward the step `now`: "Now: <now>."
    and, unless `now` is the last step, "Next: <next_step>.", joined by one space.

    A step's own final period is dropped before the sentence's, and its case and spacing are kept as the step table
    wrote them, as in training (`lerobot_rl_dataset.BaseLeRobotRlDataset._now_next_prompt` calls this).
    """
    parts = [f"Now: {now.rstrip('.')}."]
    if next_step is not None:
        parts.append(f"Next: {next_step.rstrip('.')}.")
    return " ".join(parts)


def lint_flora_step(step: str, *, name: str = "step") -> list[str]:
    """The violations of `step` as one of the two steps of a Now/Next text: it is not blank, has at most
    `MAX_FLORA_STEP_CHARACTERS` characters and names no arm with a `left arm: ` style prefix (Flora's captions name the
    hand in the sentence, "... with the right hand."), anywhere in it and in any case. `name` ("now" or "next") says
    which step the violation is about."""
    problems = []
    if not step.strip().strip(".").strip():
        problems.append(f"step empty: the {name} step is blank.")
    if len(step) > MAX_FLORA_STEP_CHARACTERS:
        problems.append(
            f"step length: the {name} step has {len(step)} characters, over {MAX_FLORA_STEP_CHARACTERS}: {step!r}."
        )
    if _ANY_ARM_PREFIX.search(step):
        problems.append(f"arm prefix: the {name} step {step!r} names its arm with a prefix; Flora captions do not.")
    return problems


def lint_now_next(
    now: str, next_step: str | None, tokenizer: TokenCounter, *, max_slots: int = TRAINING_TEXT_SLOTS
) -> list[str]:
    """The violations of the Now/Next text `now_next_prompt(now, next_step)`: each step's `lint_flora_step` and the text
    buffer, which the one text (the experts' prompt and every latent's) must fit (`lint_token_budget`)."""
    problems = lint_flora_step(now, name="now")
    if next_step is not None:
        problems.extend(lint_flora_step(next_step, name="next"))
    text = now_next_prompt(now, next_step)
    problems.extend(lint_token_budget(text, (text,), tokenizer, max_slots=max_slots))
    return problems


def lint_v1_step(step: str, *, skip_prompts: Collection[str], vocabulary: StepVocabulary) -> list[str]:
    """Rule A for an Argus v1 step, as the Argus v1 tables write them: one phrase that names no arm, or exactly
    `left arm: <phrase>; right arm: <phrase>` when the two arms do different things.

    `both arms: `, a single-arm prefix, the arms in the other order and a `;` anywhere but between the two phrases are
    violations (none occurs in the training tables, see the vocabulary's `argus_v1` bounds), as is a final period. A
    phrase is plain words with at most one trailing `(object)`, at most `MAX_V1_PHRASE_WORDS` words outside it, and
    starts with a verb of the vocabulary's lexicon whatever its case (10-21% of the tables' phrases are capitalized);
    the whole step has at most `MAX_V1_STEP_WORDS` words outside its parentheticals. `skip_prompts` are the exact texts
    training never reads at a latent.
    """
    problems = _skip_and_whitespace_problems(step, skip_prompts)
    compound = _V1_COMPOUND.fullmatch(step)
    if compound is not None:
        phrases = [compound.group("left"), compound.group("right")]
    elif _ANY_ARM_PREFIX.match(step):
        problems.append(
            f"arm prefix: {step!r} names its arms, which a v1 step does only as 'left arm: ...; right arm: ...' "
            "(not 'both arms:', one arm or the other order)."
        )
        return problems
    else:
        phrases = [step]
    num_step_words = 0
    for phrase in phrases:
        phrase_problems, num_words = _arm_phrase_problems(phrase, max_words=MAX_V1_PHRASE_WORDS, vocabulary=vocabulary)
        problems.extend(phrase_problems)
        if num_words is not None:
            num_step_words += num_words
    if num_step_words > MAX_V1_STEP_WORDS:
        problems.append(
            f"step length: {step!r} has {num_step_words} words outside its parentheticals, over {MAX_V1_STEP_WORDS}."
        )
    return [*problems, *_final_period_problems(step)]


# =============================================================================
# Served prompt styles
# =============================================================================


@dataclasses.dataclass(frozen=True)
class ServedPromptStyle:
    """A pair of prompt styles a server can publish (`prompt_style` of its metadata) and this client can plan for.

    `step_style` is the style of the steps its video latents read (`lint_latent_step`; `FLORA_V2_STYLE` for the
    Now/Next style, whose one text is `now_next_prompt` of two planned steps and is the request's prompt, read by the
    experts and by every latent, so a request carries no schedule). Otherwise the request's prompt is the episode
    prompt, or with `prompt_is_planned_subtask` the sentence of the subtask the planner names (the episode prompt,
    which only the planner and the log see, when it names none). `video_leading` is the prompt the video latents that
    find no usable frame read (see `text_embedding_lookup.leading_prompt_from_schedule`), and `text_slots` the prompt
    slots the server's text buffer has.
    """

    name: str
    published: Mapping[str, str]
    step_style: StepStyle
    prompt_is_planned_subtask: bool
    video_leading: VideoLeadingRule
    text_slots: int


NOW_NEXT_FLORA_V2 = ServedPromptStyle(
    name="now_next_flora_v2",
    published={
        "episode_prompt": "now_next",
        "latent_prompts": "now_next",
        "experts_read": "now_next",
        "step_vocabulary": "flora_v2",
    },
    step_style="flora_v2",
    prompt_is_planned_subtask=False,
    video_leading="episode_prompt",
    text_slots=TRAINING_TEXT_SLOTS,
)


# =============================================================================
# Text buffer
# =============================================================================


@dataclasses.dataclass(frozen=True)
class TokenBudget:
    """The text rows and prompt slots a request needs when every distinct latent prompt gets a slot."""

    rows: int
    slots: int


def token_budget(episode_prompt: str, latent_steps: Iterable[str], tokenizer: TokenCounter) -> TokenBudget:
    """What training's `TokenizeLatentPrompts` packs for these prompts: the episode prompt in slot 0, then each
    distinct latent prompt in a slot of its own, every one taking its tokens' rows. Prompts are told apart after the
    lookup's normalization (case, punctuation and spacing folded), as there, so a step that normalizes to the episode
    prompt shares slot 0."""
    rows = tokenizer.count_tokens(episode_prompt)
    slotted = {_prompt_text.normalize_prompt(episode_prompt)}
    for step in latent_steps:
        key = _prompt_text.normalize_prompt(step)
        if key not in slotted:
            slotted.add(key)
            rows += tokenizer.count_tokens(step)
    return TokenBudget(rows=rows, slots=len(slotted))


def lint_token_budget(
    episode_prompt: str,
    latent_steps: Sequence[str],
    tokenizer: TokenCounter,
    *,
    max_rows: int = TRAINING_TEXT_ROWS,
    max_slots: int = TRAINING_TEXT_SLOTS,
) -> list[str]:
    """The ways `episode_prompt` and `latent_steps` overflow the text buffer, which training answers by having an
    unpacked latent read the previous latent's prompt (a different prompt than the one meant)."""
    budget = token_budget(episode_prompt, latent_steps, tokenizer)
    problems = []
    if budget.rows > max_rows:
        problems.append(f"text rows: the prompts need {budget.rows} rows, over the buffer's {max_rows}.")
    if budget.slots > max_slots:
        problems.append(f"text slots: the prompts need {budget.slots} slots, over the buffer's {max_slots}.")
    return problems


def lint_sentence_collisions(sentence: str, latent_steps: Iterable[str]) -> list[str]:
    """The steps that equal `sentence` once the lookup's normalization folds case and punctuation. The sentence is what
    only the experts read, in slot 0 of the server's buffer, and a latent whose step normalizes to it would read that
    slot (`TokenizeLatentPrompts` tells prompts apart after the normalization), which the server refuses."""
    normalized_sentence = _prompt_text.normalize_prompt(sentence)
    return [
        f"slot collision: the step {step!r} equals the experts' sentence {sentence!r} once case and punctuation are "
        "folded, so a latent would read the sentence's slot."
        for step in dict.fromkeys(latent_steps)
        if _prompt_text.normalize_prompt(step) == normalized_sentence
    ]
