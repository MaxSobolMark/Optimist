# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
r"""Build the Argus step vocabulary asset, with the VLM planner's few-shot episodes, from the training step tables.

An earlier video model trained with an Argus play-by-play step per latent, led by the arm that does it (see
`optimist_core.prompt_style`). This script reads the arm-annotated step tables the training loaders read
(`<dataset>.npz` under `argus_v1_flora_v1_arms`, written by `argus_step_tables.StepTable.save`) and writes
`packages/optimist-core/src/optimist_core/argus_step_vocabulary.json.gz`, which holds:

* the verb lexicon: every first word that starts at least `--verb-min-count` arm phrases of MolmoYAM, the YAM-like
  bimanual data, and the count of every word seen in at least `--min-word-count` arm phrases of any table, which
  `prompt_style.lint_latent_step` reads;
* few-shot episodes for a planner's prompt: real MolmoYAM excerpts, 3 handovers and
  1 single-arm episode, with their timings from the episode start and the prompt annotated for the episode. A fixed
  rule picks them (see `find_excerpts` and `choose_handovers`), so a rerun picks the same ones.

From the repository root, use Python 3.12 with NumPy, pandas and a Parquet engine such as PyArrow.
Set TABLES_DIR to the directory containing the three .npz tables, MOLMO_ANNOTATIONS to MolmoYAM's
tasks_annotated.parquet and STYLE_INPUTS to the directory containing the four JSON files below.

Build both stages in a fresh directory. Without `--output`, the base build overwrites the packaged asset,
including any existing style sections. The release used all three datasets listed here. The default reads
only MolmoYAM.

    stage=$(mktemp -d)
    asset="${stage:?}/argus_step_vocabulary.json.gz"
    PYTHONPATH="$PWD/packages/optimist-core/src" python scripts/build_argus_step_vocabulary.py \
        --output "$asset" \
        --tables-dir "${TABLES_DIR:?}" --datasets molmo_yam agibot_world agibot_beta \
        --molmo-annotations "${MOLMO_ANNOTATIONS:?}"

Step texts get their arm prefix exactly as `argus_step_tables.arm_prefixed_text` writes it, which is what the
arm-prefixed training runs read.

After the base build succeeds, append the 1020 video model's `argus_v1` style to the same staged file.
This step preserves the other keys and reads summaries of the v1 tables.

* `--v1-step-stats` and `--v1-phrase-stats` provide per-table statistics for checking the bounds used by
  `prompt_style.lint_v1_step`.
* `--abc-fewshot-candidates` supplies windows of consecutive ABC subtasks with their variants and v1 steps.
  `choose_few_shot_windows` selects the planner examples from these candidates.
* `--prompt-variants` supplies the experts' training sentences for the subtask lexicon.

    PYTHONPATH="$PWD/packages/optimist-core/src" python scripts/build_argus_step_vocabulary.py \
        --output "${asset:?}" --add-style-section argus_v1 \
        --v1-step-stats "${STYLE_INPUTS:?}/o2_stats.json" --v1-phrase-stats "$STYLE_INPUTS/o2_stats2.json" \
        --abc-fewshot-candidates "$STYLE_INPUTS/abc_fewshot_candidates.json" \
        --prompt-variants "$STYLE_INPUTS/prompt_variants.json"

Compare the full decoded JSON with the packaged asset before replacing it, including counts, examples, timings
and style bounds. The builder always records the historical source URIs, even for different local inputs.
Record the actual input revisions and checksums separately. The logs include example prompts.
"""

import argparse
import collections
from collections.abc import Mapping, Sequence
import dataclasses
import gzip
import io
import json
import pathlib
import re

import numpy as np

from optimist_core import prompt_style as _prompt_style

SOURCE_URI_PREFIX = "gs://YOUR-EU-DATA/step_tables/argus_v1_flora_v1_arms"
V1_SOURCE_URI_PREFIX = "gs://YOUR-EU-LABELS/argus_pbp/step_tables/v1"
PROMPT_VARIANTS_URI = "gs://YOUR-US-TEXT/ltx25_text_features_prompt_variants_v2/prompt_variants.json"
V1_TABLES = ("molmo_yam", "agibot_world", "abc")
V1_FPS = 30.0
# Share of the v1 phrases that `prompt_style.MAX_V1_PHRASE_WORDS` must cover, and of the steps `MAX_V1_STEP_WORDS` must.
V1_PHRASE_COVERAGE = 0.999
V1_STEP_COVERAGE = 0.99
NUM_FEW_SHOT_WINDOWS = 3
_FORBIDDEN_V1_STEP_COUNTS = {
    "both_arms": "both_arms",
    "single_arm_prefix": "single_arm_prefix",
    "reversed_compound": "compound_reversed",
    "final_period": "final_period",
    "nested_prefix": "nested_prefix",
    "unprefixed_with_arm_colon": "unprefixed_but_contains_arm_colon",
}
_PERCENTILES = ("p50", "p90", "p95", "p99", "p99.9", "p100")
_SUBTASK_STATS_KEYS = (
    "annotated_episodes",
    "segments",
    "meta_segments",
    "meta_share",
    "meta_breakdown",
    "subtask_seconds_non_meta",
    "subtask_words_raw_non_meta",
    "subtask_words_canonical_non_meta",
    "handover_subtask_seconds",
    "share_non_meta_with_variants",
)
_WORD = re.compile(r"[a-z0-9']+")
DEFAULT_OUTPUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "packages/optimist-core/src/optimist_core/argus_step_vocabulary.json.gz"
)
STEP_TABLE_FORMAT_VERSION = 1
LEXICON_DATASET = "molmo_yam"
MAX_ASSET_BYTES = 300_000
# The median arm phrase of MolmoYAM has 4 words outside its parenthetical; excerpts near it rank first.
TYPICAL_PHRASE_WORDS = 4

_STEP_ARMS_WITH_PREFIX = ("left arm:", "right arm:", "both arms:")
# Steps of MolmoYAM that hand an object from one gripper to the other: "release X to right gripper", "grasp X from left
# gripper", "present X", "approach cup handoff", "transfer cup to right gripper".
_HANDOVER = re.compile(
    r"(?:to|from) (?:the )?(?:other|left|right) (?:gripper|arm|hand)|hand-?(?:off|over)|\btransfer|\bpresent\b",
    re.IGNORECASE,
)
_LEFT_TO_RIGHT = re.compile(r"(?:to (?:the )?right gripper|from (?:the )?left gripper)", re.IGNORECASE)
_RIGHT_TO_LEFT = re.compile(r"(?:to (?:the )?left gripper|from (?:the )?right gripper)", re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class Table:
    """The arrays of one step table that this script reads, with every step's text led by its arm."""

    dataset: str
    repo_ids: tuple[str, ...]
    episode_repo_index: np.ndarray
    episode_index: np.ndarray
    episode_fps: np.ndarray
    episode_caption_index: np.ndarray
    captions: tuple[str, ...]
    step_episode_row: np.ndarray
    step_start_frame: np.ndarray
    step_end_frame: np.ndarray
    step_texts: tuple[str, ...]
    num_unprefixed_steps: int

    @property
    def num_episodes(self) -> int:
        return len(self.episode_index)

    def episode_steps(self) -> list[tuple[int, int]]:
        """The first and one-past-last step row of every episode (empty for an unlabeled one)."""
        bounds = np.zeros((self.num_episodes, 2), dtype=np.int64)
        rows, first, counts = np.unique(self.step_episode_row, return_index=True, return_counts=True)
        bounds[rows, 0] = first
        bounds[rows, 1] = first + counts
        return [(int(start), int(end)) for start, end in bounds]


def arm_prefixed_text(text: str, arm: str) -> str:
    """`text` led by the arm it describes, unchanged when its arm is unknown or it already names its arms; the rule of
    `argus_step_tables.arm_prefixed_text`. The loaders strip the result, so `read_table` does too."""
    if not arm or text.startswith(_STEP_ARMS_WITH_PREFIX):
        return text
    return f"{'both arms' if arm == 'both' else f'{arm} arm'}: {text}"


def _decode_strings(data: Mapping[str, np.ndarray], name: str) -> list[str]:
    blob = data[f"{name}_utf8"].tobytes()
    offsets = data[f"{name}_offsets"]
    return [blob[offsets[i] : offsets[i + 1]].decode("utf-8") for i in range(len(offsets) - 1)]


def read_table(path: pathlib.Path) -> Table:
    """Read an arm-annotated step table, as `argus_step_tables.StepTable.load` does."""
    with np.load(path, allow_pickle=False) as data:
        version = int(data["format_version"])
        if version != STEP_TABLE_FORMAT_VERSION:
            raise ValueError(f"{path} has step table format {version}, expected {STEP_TABLE_FORMAT_VERSION}.")
        dataset = str(data["dataset"])
        if dataset != path.stem:
            raise ValueError(f"{path} holds the {dataset} table.")
        if "step_arms_utf8" not in data:
            raise ValueError(f"{path} has no step_arms, so its steps cannot be led by their arms.")
        texts = _decode_strings(data, "step_texts")
        arms = _decode_strings(data, "step_arms")
        prefixed = tuple(arm_prefixed_text(text, arm).strip() for text, arm in zip(texts, arms, strict=True))
        return Table(
            dataset=dataset,
            repo_ids=tuple(str(repo_id) for repo_id in data["repo_ids"]),
            episode_repo_index=data["episode_repo_index"],
            episode_index=data["episode_index"],
            episode_fps=data["episode_fps"],
            episode_caption_index=data["episode_caption_index"],
            captions=tuple(str(caption) for caption in data["captions"]),
            step_episode_row=data["step_episode_row"],
            step_start_frame=data["step_start_frame"],
            step_end_frame=data["step_end_frame"],
            step_texts=prefixed,
            num_unprefixed_steps=sum(not text.startswith(_STEP_ARMS_WITH_PREFIX) for text in prefixed),
        )


# =============================================================================
# Vocabulary
# =============================================================================


def count_vocabulary(
    tables: Sequence[Table], *, verb_min_count: int, min_word_count: int
) -> tuple[dict[str, int], dict[str, int]]:
    """The verb lexicon (first words of `LEXICON_DATASET` arm phrases) and the words of every table's arm phrases, each
    with its count and most frequent first, keeping the verbs seen `verb_min_count` times and the words
    `min_word_count` times."""
    verb_counts: collections.Counter[str] = collections.Counter()
    word_counts: collections.Counter[str] = collections.Counter()
    for table in tables:
        for text, count in collections.Counter(table.step_texts).items():
            for phrase in _prompt_style.arm_phrases(text):
                if table.dataset == LEXICON_DATASET:
                    verb_counts[_prompt_style.first_word(phrase)] += count
                for word in set(_prompt_style.phrase_words(phrase)):
                    word_counts[word] += count
    verb_counts.pop("", None)
    return (
        _most_frequent_first({verb: count for verb, count in verb_counts.items() if count >= verb_min_count}),
        _most_frequent_first({word: count for word, count in word_counts.items() if count >= min_word_count}),
    )


def _most_frequent_first(counts: Mapping[str, int]) -> dict[str, int]:
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def rule_a_report(table: Table, vocabulary: _prompt_style.StepVocabulary) -> tuple[dict[str, bool], dict[str, float]]:
    """Which distinct steps of `table` pass rule A, and the share of its steps that do, that fail each way, and that
    list the arms in an order rule A does not accept."""
    step_counts = collections.Counter(table.step_texts)
    passes = {}
    failures: collections.Counter[str] = collections.Counter()
    for text, count in step_counts.items():
        problems = _prompt_style.lint_latent_step(text, skip_prompts=(), vocabulary=vocabulary)
        passes[text] = not problems
        for kind in {_prompt_style.problem_category(problem) for problem in problems}:
            failures[kind] += count
    total = sum(step_counts.values())
    reversed_arms = sum(
        count for text, count in step_counts.items() if text.startswith("right arm:") and "; left arm:" in text
    )
    report = {
        "rule_a_coverage": sum(count for text, count in step_counts.items() if passes[text]) / total,
        "reversed_compound_share": reversed_arms / total,
        "unprefixed_share": table.num_unprefixed_steps / total,
        **{f"fails: {kind}": failures[kind] / total for kind, _ in sorted(failures.items())},
    }
    return passes, report


def write_vocabulary_asset(
    path: pathlib.Path,
    *,
    verb_counts: Mapping[str, int],
    word_counts: Mapping[str, int],
    min_word_count: int,
    verb_min_count: int,
    sources: Mapping[str, Mapping[str, object]],
    few_shot_episodes: Sequence[Mapping[str, object]],
) -> int:
    """Write the vocabulary asset (deterministically: sorted counts, no timestamp) and return its size in bytes."""
    asset = {
        "format_version": _prompt_style.STEP_VOCABULARY_FORMAT_VERSION,
        "generated_by": "scripts/build_argus_step_vocabulary.py",
        "verb_source": LEXICON_DATASET,
        "verb_min_count": verb_min_count,
        "min_word_count": min_word_count,
        "verb_counts": verb_counts,
        "word_counts": word_counts,
        "sources": sources,
        "few_shot_episodes": few_shot_episodes,
    }
    return _write_asset(path, asset)


def _write_asset(path: pathlib.Path, asset: Mapping[str, object]) -> int:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as file:
        file.write(json.dumps(asset, separators=(",", ":"), sort_keys=False).encode("utf-8"))
    if buffer.tell() > MAX_ASSET_BYTES:
        raise ValueError(
            f"The vocabulary asset is {buffer.tell()} bytes, over {MAX_ASSET_BYTES}; count fewer --datasets, or raise "
            "--min-word-count together with prompt_style.DEFAULT_MIN_WORD_COUNT (or --min-subtask-word-count)."
        )
    path.write_bytes(buffer.getvalue())
    return buffer.tell()


# =============================================================================
# Few-shot episodes
# =============================================================================


@dataclasses.dataclass(frozen=True)
class Excerpt:
    """Consecutive steps of one episode, with their times from the episode start."""

    kind: str
    direction: str
    score: tuple[float, ...]
    episode_row: int
    first_step: int
    steps: tuple[tuple[float, float, str], ...]


def read_episode_tasks(annotations_path: pathlib.Path, table: Table) -> list[str]:
    """The prompt annotated for each episode of `table`, which MolmoYAM training reads as the sample prompt (slot 0):
    the `task` column of the dataset's `meta/tasks_annotated.parquet`, indexed by LeRobot episode index. The table's
    own `captions` are only the 34 task categories of the dataset."""
    import pandas as pd

    annotated = pd.read_parquet(annotations_path)["task"]
    table_episodes = {int(episode_index) for episode_index in table.episode_index}
    annotated_episodes = {int(episode_index) for episode_index in annotated.index}
    if table_episodes != annotated_episodes:
        raise ValueError(
            f"{annotations_path} annotates {len(annotated_episodes)} episodes, the {table.dataset} table has "
            f"{len(table_episodes)}; {len(table_episodes - annotated_episodes)} table episodes are missing and "
            f"{len(annotated_episodes - table_episodes)} annotated episodes are not in the table."
        )
    return [str(annotated.loc[int(episode_index)]) for episode_index in table.episode_index]


def _handover_direction(steps: Sequence[str]) -> str:
    text = " ".join(steps)
    left_to_right = bool(_LEFT_TO_RIGHT.search(text))
    right_to_left = bool(_RIGHT_TO_LEFT.search(text))
    return {(True, False): "left_to_right", (False, True): "right_to_left"}.get((left_to_right, right_to_left), "both")


def _is_single_arm_throughout(texts: Sequence[str]) -> bool:
    """Whether every step is led by the same one of `left arm:` and `right arm:`, with no second arm phrase."""
    prefixes = {text.split(": ", 1)[0] for text in texts}
    return len(prefixes) == 1 and prefixes <= {"left arm", "right arm"} and not any("; " in text for text in texts)


def _num_objects_named_in_task(phrases: Sequence[str], task: str) -> int:
    """How many of `phrases` end in an `(object)` whose last word, in singular, is also a word of the task."""
    task_words = {_singular(word) for word in re.findall(r"[a-z0-9']+", task.lower())}
    count = 0
    for phrase in phrases:
        match = re.search(r"\(([^()]+)\)$", phrase)
        if match is not None and _singular(match.group(1).lower().split()[-1]) in task_words:
            count += 1
    return count


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def find_excerpts(
    table: Table,
    passes: Mapping[str, bool],
    episode_tasks: Sequence[str],
    *,
    num_steps: int,
    max_gap_s: float,
) -> tuple[list[Excerpt], list[Excerpt]]:
    """The best excerpt of each episode of two kinds: `num_steps` consecutive steps that hand an object over (at least
    two handover steps), and `num_steps` consecutive steps of a single arm with no handover. An episode qualifies when
    its task is a rule C prompt; an excerpt's steps all pass rule A, start their phrases with a lowercase letter (as
    the planner's style description asks) and are at most `max_gap_s` apart. Excerpts rank by handover steps (up to 4)
    or verb variety, then by how many phrases name an object the episode's task mentions and how many name any object in
    parentheses, then by how close their phrases are to
    `TYPICAL_PHRASE_WORDS` words and how short the episode's task is."""
    handover_excerpts: list[Excerpt] = []
    single_arm_excerpts: list[Excerpt] = []
    is_handover = [bool(_HANDOVER.search(text)) for text in table.step_texts]
    for episode_row, (first, end) in enumerate(table.episode_steps()):
        if end - first < num_steps or _prompt_style.lint_episode_prompt(episode_tasks[episode_row]):
            continue
        fps = float(table.episode_fps[episode_row])
        task_words = len(episode_tasks[episode_row].split())
        episode_handovers: list[Excerpt] = []
        episode_single_arm: list[Excerpt] = []
        for start in range(first, end - num_steps + 1):
            window = range(start, start + num_steps)
            texts = [table.step_texts[row] for row in window]
            if not all(passes[text] for text in texts):
                continue
            starts = table.step_start_frame[start : start + num_steps] / fps
            ends = table.step_end_frame[start : start + num_steps] / fps
            if np.any(starts[1:] - ends[:-1] > max_gap_s):
                continue
            phrases = [phrase for text in texts for phrase in _prompt_style.arm_phrases(text)]
            if not all(phrase[:1].islower() for phrase in phrases):
                continue
            num_objects = sum(phrase.endswith(")") for phrase in phrases)
            num_in_task = _num_objects_named_in_task(phrases, episode_tasks[episode_row])
            words_per_phrase = np.mean([len(_prompt_style.phrase_words(phrase)) for phrase in phrases])
            distance_from_typical = round(abs(float(words_per_phrase) - TYPICAL_PHRASE_WORDS), 3)
            steps = tuple(
                (round(float(step_start), 2), round(float(step_end), 2), text)
                for step_start, step_end, text in zip(starts, ends, texts, strict=True)
            )
            num_handover = sum(is_handover[row] for row in window)
            if num_handover >= 2:
                num_bottle_mentions = sum("bottle" in text for text in texts)
                score = (
                    min(num_handover, 4),
                    num_in_task,
                    num_objects,
                    -distance_from_typical,
                    num_bottle_mentions,
                    -task_words,
                    -episode_row,
                    -start,
                )
                direction = _handover_direction(texts)
                episode_handovers.append(Excerpt("handover", direction, score, episode_row, start, steps))
            elif num_handover == 0 and _is_single_arm_throughout(texts):
                num_verbs = len({_prompt_style.first_word(_prompt_style.arm_phrases(text)[0]) for text in texts})
                score = (num_verbs, num_in_task, num_objects, -distance_from_typical, -task_words, -episode_row, -start)
                episode_single_arm.append(Excerpt("single_arm", "", score, episode_row, start, steps))
        if episode_handovers:
            handover_excerpts.append(max(episode_handovers, key=lambda excerpt: excerpt.score))
        if episode_single_arm:
            single_arm_excerpts.append(max(episode_single_arm, key=lambda excerpt: excerpt.score))
    return handover_excerpts, single_arm_excerpts


def choose_handovers(
    candidates: Sequence[Excerpt], episode_tasks: Sequence[str], *, num_examples: int
) -> list[Excerpt]:
    """The best candidate first, then repeatedly the best one whose task is new and whose handover direction is not yet
    covered (the best one of a new task once every direction is covered)."""
    ranked = sorted(candidates, key=lambda excerpt: excerpt.score, reverse=True)
    chosen: list[Excerpt] = []
    while len(chosen) < num_examples:
        seen_directions = {excerpt.direction for excerpt in chosen}
        seen_tasks = {episode_tasks[excerpt.episode_row] for excerpt in chosen}
        fresh = [excerpt for excerpt in ranked if episode_tasks[excerpt.episode_row] not in seen_tasks]
        if not fresh:
            raise ValueError(f"Only {len(chosen)} handover excerpts of distinct tasks qualify, need {num_examples}.")
        new_direction = [excerpt for excerpt in fresh if excerpt.direction not in seen_directions]
        chosen.append((new_direction or fresh)[0])
    return chosen


def describe_excerpt(table: Table, episode_tasks: Sequence[str], excerpt: Excerpt) -> dict[str, object]:
    row = excerpt.episode_row
    return {
        "kind": excerpt.kind,
        "direction": excerpt.direction,
        "dataset": table.dataset,
        "repo_id": table.repo_ids[table.episode_repo_index[row]],
        "episode_index": int(table.episode_index[row]),
        "first_step_row": excerpt.first_step,
        "fps": float(table.episode_fps[row]),
        "task": episode_tasks[row],
        "steps": [list(step) for step in excerpt.steps],
    }


# =============================================================================
# The argus_v1 style section
# =============================================================================


def v1_bounds(
    step_stats: Mapping[str, Mapping[str, object]], phrase_stats: Mapping[str, Mapping[str, object]]
) -> dict[str, object]:
    """The statistics of the Argus v1 step tables that `prompt_style.lint_v1_step` is bounded by, per table, from the two
    summaries of the tables' step texts; raises when a table contradicts a rule of the lint or its bounds.

    A table must have no step the lint forbids (`both arms:`, a single-arm prefix, a compound in the other order, a
    final period, a prefix inside an unprefixed phrase), the frame rate `V1_FPS`, and its phrases and steps within the
    lint's word bounds for `V1_PHRASE_COVERAGE` and `V1_STEP_COVERAGE` of them.
    """
    if set(step_stats) != set(phrase_stats) or not set(step_stats) >= set(V1_TABLES):
        raise ValueError(
            f"The step statistics cover {sorted(step_stats)} and the phrase statistics {sorted(phrase_stats)}; both "
            f"must cover {V1_TABLES}."
        )
    tables = {}
    for table in V1_TABLES:
        steps, phrases = step_stats[table], phrase_stats[table]
        counts = steps["count"]
        forbidden = {name: int(counts.get(key, 0)) for name, key in _FORBIDDEN_V1_STEP_COUNTS.items()}
        if any(forbidden.values()):
            raise ValueError(f"The v1 {table} table has steps the lint forbids: {forbidden}.")
        if set(steps["fps_values"]) != {str(V1_FPS)}:
            raise ValueError(f"The v1 {table} table runs at {steps['fps_values']}, not {V1_FPS} fps.")
        phrase_coverage = phrases["phrase_words_excl_paren_cdf"][str(_prompt_style.MAX_V1_PHRASE_WORDS)]
        step_coverage = phrases["step_words_excl_paren_cdf"][str(_prompt_style.MAX_V1_STEP_WORDS)]
        if phrase_coverage < V1_PHRASE_COVERAGE or step_coverage < V1_STEP_COVERAGE:
            raise ValueError(
                f"The v1 {table} table has {phrase_coverage:.5f} of its phrases within "
                f"{_prompt_style.MAX_V1_PHRASE_WORDS} words (needs {V1_PHRASE_COVERAGE}) and "
                f"{step_coverage:.5f} of its steps within {_prompt_style.MAX_V1_STEP_WORDS} (needs {V1_STEP_COVERAGE})."
            )
        tables[table] = {
            "object": f"{V1_SOURCE_URI_PREFIX}/{table}.npz",
            "num_steps": steps["num_steps"],
            "num_phrases": phrases["num_phrases"],
            "episode_fps": [V1_FPS],
            "share_unprefixed": round(steps["share"]["unprefixed"], 5),
            "share_native_compound": round(steps["share"]["compound_native"], 5),
            "forbidden_step_counts": forbidden,
            "phrase_words_excl_parenthetical": {name: steps["phrase_words"][name] for name in _PERCENTILES},
            "step_words_excl_prefix_and_parenthetical": {
                name: steps["step_words_excl_prefix_and_paren"][name] for name in _PERCENTILES
            },
            "phrase_words_cdf": phrases["phrase_words_excl_paren_cdf"],
            "step_words_cdf": phrases["step_words_excl_paren_cdf"],
            "first_word_coverage_of_top_205": phrases["first_word_coverage_topK"]["205"],
        }
    return {
        "lint": {
            "max_phrase_words": _prompt_style.MAX_V1_PHRASE_WORDS,
            "warn_phrase_words": _prompt_style.WARN_V1_PHRASE_WORDS,
            "max_step_words": _prompt_style.MAX_V1_STEP_WORDS,
        },
        "tables": tables,
    }


def subtask_word_counts(
    variants_by_prompt: Mapping[str, Sequence[str]], *, min_count: int
) -> tuple[dict[str, int], int]:
    """How many of the prompt variants contain each word (lowercase `[a-z0-9']+` words), most frequent first and
    keeping those in at least `min_count`, and the number of variants counted. The variants are the sentences the
    experts trained on, so this is the vocabulary of their prompts."""
    counts: collections.Counter[str] = collections.Counter()
    num_variants = 0
    for variants in variants_by_prompt.values():
        for variant in variants:
            num_variants += 1
            counts.update(set(_WORD.findall(variant.lower())))
    return _most_frequent_first({word: count for word, count in counts.items() if count >= min_count}), num_variants


def is_few_shot_candidate(candidate: Mapping[str, object], vocabulary: _prompt_style.StepVocabulary) -> bool:
    """Whether an extracted ABC window shows a planner a handover of a named object in the style the lints accept: a
    handover window at `V1_FPS` that names the object handed over and has no bottle (ABC annotates no bottle handover,
    so a window that mentions one is another task's), whose every subtask sentence passes `lint_subtask_sentence` and
    whose every v1 step passes `lint_latent_step` and lies in time order."""
    subtasks = candidate["subtasks"]
    if (
        candidate["category"] != "handover"
        or not candidate["handover_object"]
        or candidate["window_has_bottle"]
        or candidate["fps"] != V1_FPS
    ):
        return False
    for subtask in subtasks:
        if _prompt_style.lint_subtask_sentence(subtask["house_style_canonical"]):
            return False
        for step in subtask["v1_steps"]:
            if not 0 <= step["start_s"] < step["end_s"] or _prompt_style.lint_latent_step(
                step["text"], skip_prompts=(), vocabulary=vocabulary, style=_prompt_style.ARGUS_V1_STYLE
            ):
                return False
    return True


def choose_few_shot_windows(
    candidates: Sequence[Mapping[str, object]], vocabulary: _prompt_style.StepVocabulary, *, num_windows: int
) -> list[Mapping[str, object]]:
    """The first `num_windows` of `candidates`, in the order the extraction ranked them (named objects it prefers
    first), that `is_few_shot_candidate` accepts."""
    chosen = [candidate for candidate in candidates if is_few_shot_candidate(candidate, vocabulary)][:num_windows]
    if len(chosen) < num_windows:
        raise ValueError(f"Only {len(chosen)} of {len(candidates)} candidate windows qualify, need {num_windows}.")
    return chosen


def describe_window(candidate: Mapping[str, object]) -> dict[str, object]:
    """A few-shot window as the asset records it: the task, each subtask (its span, the annotated label, the sentence
    and variants the experts read) and every v1 step that overlaps one, once, in time order."""
    subtasks = candidate["subtasks"]
    steps = sorted(
        {(step["start_s"], step["end_s"], step["text"]) for subtask in subtasks for step in subtask["v1_steps"]}
    )
    return {
        "kind": candidate["category"],
        "dataset": "abc",
        "episode_index": candidate["episode_index"],
        "fps": candidate["fps"],
        "task": candidate["episode_task"],
        "handover_object": candidate["handover_object"],
        "handover_direction": candidate["handover_direction"],
        "subtasks": [
            {
                "start_s": subtask["start_s"],
                "end_s": subtask["end_s"],
                "label": subtask["raw_action_text"],
                "sentence": subtask["house_style_canonical"],
                "variants": subtask["all_variants"],
                "num_variants": subtask["num_variants"],
            }
            for subtask in subtasks
        ],
        "steps": [list(step) for step in steps],
    }


def argus_v1_section(
    *,
    step_stats: Mapping[str, Mapping[str, object]],
    phrase_stats: Mapping[str, Mapping[str, object]],
    candidates_file: Mapping[str, object],
    variants_by_prompt: Mapping[str, Sequence[str]],
    vocabulary: _prompt_style.StepVocabulary,
    min_subtask_word_count: int,
    num_windows: int,
) -> dict[str, object]:
    """The `argus_v1` section of the asset: the bounds of the v1 lint, the subtask lexicon and statistics, and the
    planner's few-shot windows (see `prompt_style.StyleVocabulary`)."""
    word_counts, num_variants = subtask_word_counts(variants_by_prompt, min_count=min_subtask_word_count)
    windows = choose_few_shot_windows(candidates_file["candidates"], vocabulary, num_windows=num_windows)
    stats = candidates_file["subtask_stats_across_abc"]
    return {
        "bounds": v1_bounds(step_stats, phrase_stats),
        "sources": {
            "v1_tables": V1_SOURCE_URI_PREFIX,
            "prompt_variants": PROMPT_VARIANTS_URI,
            "num_prompts": len(variants_by_prompt),
            "num_variants": num_variants,
        },
        "subtask_min_word_count": min_subtask_word_count,
        "subtask_word_counts": word_counts,
        "subtask_stats": {key: stats[key] for key in _SUBTASK_STATS_KEYS},
        "few_shot_windows": [describe_window(window) for window in windows],
    }


def add_style_section(path: pathlib.Path, style: str, section: Mapping[str, object]) -> int:
    """Add (or replace) the `style` section under `styles` of the asset at `path` and return its new size in bytes.

    The asset is read back as JSON and has to re-serialize to the very text it was read from, so no other key can change
    by being rewritten; the section is appended after them.
    """
    with gzip.open(path, "rt", encoding="utf-8") as file:
        text = file.read()
    asset = json.loads(text)
    if json.dumps(asset, separators=(",", ":"), sort_keys=False) != text:
        raise ValueError(f"{path} does not re-serialize to itself, so rewriting it could change its existing keys.")
    styles = asset.pop("styles", {})
    return _write_asset(path, {**asset, "styles": {**styles, style: section}})


# =============================================================================
# Entry point
# =============================================================================


def add_argus_v1_section_main(args: argparse.Namespace) -> None:
    missing = [
        flag
        for flag, value in (
            ("--v1-step-stats", args.v1_step_stats),
            ("--v1-phrase-stats", args.v1_phrase_stats),
            ("--abc-fewshot-candidates", args.abc_fewshot_candidates),
            ("--prompt-variants", args.prompt_variants),
        )
        if value is None
    ]
    if missing:
        raise ValueError(f"--add-style-section needs {missing}.")
    section = argus_v1_section(
        step_stats=json.loads(args.v1_step_stats.read_text()),
        phrase_stats=json.loads(args.v1_phrase_stats.read_text()),
        candidates_file=json.loads(args.abc_fewshot_candidates.read_text()),
        variants_by_prompt=json.loads(args.prompt_variants.read_text()),
        vocabulary=_prompt_style.load_step_vocabulary(args.output),
        min_subtask_word_count=args.min_subtask_word_count,
        num_windows=args.num_few_shot_windows,
    )
    for window in section["few_shot_windows"]:
        print(f"{window['kind']} {window['dataset']} episode {window['episode_index']}: {window['task']}")
        for subtask in window["subtasks"]:
            print(f"  {subtask['start_s']:7.2f}-{subtask['end_s']:7.2f} s: {subtask['sentence']}")
        for start, end, text in window["steps"]:
            print(f"    {start:7.2f}-{end:7.2f} s: {text}")
    num_variants = section["sources"]["num_variants"]
    print(f"subtask lexicon: {len(section['subtask_word_counts'])} words from {num_variants} variants")
    size = add_style_section(args.output, args.add_style_section, section)
    print(f"wrote the {args.add_style_section} section to {args.output} ({size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables-dir", type=pathlib.Path, help="Directory holding `<dataset>.npz`.")
    parser.add_argument("--datasets", nargs="+", default=[LEXICON_DATASET], help="Tables whose words are counted.")
    parser.add_argument(
        "--molmo-annotations",
        type=pathlib.Path,
        help="MolmoYAM's `meta/tasks_annotated.parquet`: the prompt of each episode.",
    )
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-word-count", type=int, default=_prompt_style.DEFAULT_MIN_WORD_COUNT)
    parser.add_argument("--verb-min-count", type=int, default=_prompt_style.VERB_LEXICON_MIN_COUNT)
    parser.add_argument("--excerpt-steps", type=int, default=8, help="Consecutive steps of a few-shot excerpt.")
    parser.add_argument("--max-gap-s", type=float, default=1.0, help="Longest pause between steps of an excerpt.")
    parser.add_argument("--num-handovers", type=int, default=3)
    parser.add_argument("--num-candidates-shown", type=int, default=8)
    parser.add_argument(
        "--add-style-section",
        choices=[_prompt_style.ARGUS_V1_STYLE],
        help="Add this style's section to the asset at --output instead of building the asset from the tables.",
    )
    parser.add_argument("--v1-step-stats", type=pathlib.Path, help="Per-table statistics of the v1 step texts.")
    parser.add_argument("--v1-phrase-stats", type=pathlib.Path, help="Per-table phrase statistics of the v1 steps.")
    parser.add_argument("--abc-fewshot-candidates", type=pathlib.Path, help="Extracted windows of ABC subtasks.")
    parser.add_argument("--prompt-variants", type=pathlib.Path, help="The experts' `prompt_variants.json`.")
    parser.add_argument("--min-subtask-word-count", type=int, default=_prompt_style.DEFAULT_MIN_WORD_COUNT)
    parser.add_argument("--num-few-shot-windows", type=int, default=NUM_FEW_SHOT_WINDOWS)
    args = parser.parse_args()
    if args.add_style_section is not None:
        add_argus_v1_section_main(args)
        return
    if args.tables_dir is None or args.molmo_annotations is None:
        raise ValueError("Building the asset from the tables needs --tables-dir and --molmo-annotations.")
    if LEXICON_DATASET not in args.datasets:
        raise ValueError(f"The verb lexicon comes from {LEXICON_DATASET}; add it to --datasets.")

    tables = [read_table(args.tables_dir / f"{dataset}.npz") for dataset in args.datasets]
    verb_counts, word_counts = count_vocabulary(
        tables, verb_min_count=args.verb_min_count, min_word_count=args.min_word_count
    )
    vocabulary = _prompt_style.StepVocabulary(
        verb_counts=verb_counts,
        verb_min_count=args.verb_min_count,
        word_counts=word_counts,
        min_word_count=args.min_word_count,
        sources={},
        few_shot_episodes=(),
    )
    print(f"verb lexicon: {len(verb_counts)} verbs; words seen >= {args.min_word_count} times: {len(word_counts)}")

    sources = {}
    passes_by_dataset = {}
    for table in tables:
        passes, report = rule_a_report(table, vocabulary)
        passes_by_dataset[table.dataset] = passes
        print(f"{table.dataset}: {table.num_episodes} episodes, {len(table.step_texts)} steps")
        for name, value in report.items():
            print(f"  {name}: {value:.4f}")
        sources[table.dataset] = {
            "object": f"{SOURCE_URI_PREFIX}/{table.dataset}.npz",
            "num_episodes": table.num_episodes,
            "num_steps": len(table.step_texts),
            "episode_fps": sorted({float(fps) for fps in table.episode_fps}),
            **{name: round(value, 5) for name, value in report.items()},
        }

    molmo = next(table for table in tables if table.dataset == LEXICON_DATASET)
    episode_tasks = read_episode_tasks(args.molmo_annotations, molmo)
    handovers, single_arm = find_excerpts(
        molmo,
        passes_by_dataset[LEXICON_DATASET],
        episode_tasks,
        num_steps=args.excerpt_steps,
        max_gap_s=args.max_gap_s,
    )
    print(
        f"{len(handovers)} handover and {len(single_arm)} single-arm episodes with a {args.excerpt_steps}-step excerpt"
    )
    for name, candidates in (("handover", handovers), ("single-arm", single_arm)):
        print(f"top {name} candidates:")
        ranked = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
        for excerpt in ranked[: args.num_candidates_shown]:
            print(
                f"  episode row {excerpt.episode_row} score {excerpt.score} {excerpt.direction}: "
                f"{episode_tasks[excerpt.episode_row]}"
            )
    if not single_arm:
        raise ValueError("No single-arm excerpt qualifies.")
    chosen = [
        *choose_handovers(handovers, episode_tasks, num_examples=args.num_handovers),
        max(single_arm, key=lambda excerpt: excerpt.score),
    ]
    few_shot_episodes = [describe_excerpt(molmo, episode_tasks, excerpt) for excerpt in chosen]
    for example in few_shot_episodes:
        print(
            f"{example['kind']} {example['direction']} {example['repo_id']} episode {example['episode_index']}: "
            f"{example['task']}"
        )
        for start, end, text in example["steps"]:
            print(f"  {start:6.2f}-{end:6.2f} s: {text}")

    size = write_vocabulary_asset(
        args.output,
        verb_counts=verb_counts,
        word_counts=word_counts,
        min_word_count=args.min_word_count,
        verb_min_count=args.verb_min_count,
        sources=sources,
        few_shot_episodes=few_shot_episodes,
    )
    print(f"wrote {args.output} ({size} bytes)")


if __name__ == "__main__":
    main()
