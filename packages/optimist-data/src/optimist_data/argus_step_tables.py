"""Per-dataset tables of timed episode steps (Argus play-by-play or Flora subtasks), keyed the way the training loaders
key episodes.

A step table lists, for one training dataset, every labelled episode and its ordered steps in that episode's own
frame clock (the LeRobot repository's declared fps): each table maps the labels onto the episodes of the LeRobot
repositories in its `repo_ids`. A loader turns a table into `EpisodeStepPrompts`, the steps of just the episodes it
samples, so every frame of a labelled episode can be prompted with the step that covers it.

`StepGoals` adds, to the steps of one table, relabelled goals: instructions a step's clip does not carry out, which a
value function is trained on as goals the clip fails.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import hashlib
import io
import json
import logging
from typing import Any

import etils.epath as epath
import numpy as np

import optimist_core.array_typing as at

STEP_TABLE_FORMAT_VERSION = 1
STEP_GOALS_FORMAT_VERSION = 1
# Values of a table's `dataset` field, which is also its file name (`<dataset>.npz`) under
# `JointLeRobotDataConfig.argus_step_tables_dir` or `flora_step_tables_dir`, and that of its `StepGoals` under
# `flora_step_goals_dir`.
DATASET_NAMES = (
    "agibot_beta",
    "agibot_world",
    "molmo_yam",
    "abc",
    "robocoin",
    "fineart",
    "realsource",
    "worldengine",
    "robomind2",
    "human_1m",
    "hifi_umi",
    "hy_embodied",
    "openneodata_single",
    "openneodata_umi",
    "droid",
)


# Values of `StepTable.step_arms`: the arm a step describes, or "" where the labels do not say.
STEP_ARMS = ("left", "right", "both", "")
# Texts that already begin by naming their arms, such as the "left arm: ...; right arm: ..." steps where the two arms
# do different things.
_ARM_PREFIXES = ("left arm:", "right arm:", "both arms:")


def arm_prefixed_text(text: str, arm: str) -> str:
    """`text` led by the arm it describes ("left arm: ...", "right arm: ...", "both arms: ..."), unchanged when its arm
    is unknown or it already begins by naming its arms."""
    if not arm or text.startswith(_ARM_PREFIXES):
        return text
    arm_label = "both arms" if arm == "both" else f"{arm} arm"
    return f"{arm_label}: {text}"


@dataclasses.dataclass(frozen=True)
class StepTable:
    """Episodes of one dataset with their play-by-play steps.

    Episode arrays are indexed by episode row, step arrays by step row; `step_episode_row` maps each step to
    its episode. Steps of one episode are stored contiguously in time order, so
    `step_episode_row` is non-decreasing. Frames count rows of the LeRobot episode from its first frame:
    `step_end_frame` is exclusive and never exceeds `episode_num_frames`. Each episode's caption is the LeRobot
    dataset's task string, cut at the first " | " (AgiBot Beta appends an "Initial position" description after it).
    `step_arms`, when present, names the arm each step describes ("left", "right", "both", or "" where the labels
    do not say); `with_arm_prefixes` writes it into the step texts.
    """

    dataset: str
    repo_ids: tuple[str, ...]
    episode_repo_index: at.Int[np.ndarray, " episodes"]
    episode_index: at.Int[np.ndarray, " episodes"]
    episode_num_frames: at.Int[np.ndarray, " episodes"]
    episode_fps: at.Float[np.ndarray, " episodes"]
    episode_caption_index: at.Int[np.ndarray, " episodes"]
    captions: tuple[str, ...]
    step_episode_row: at.Int[np.ndarray, " steps"]
    step_start_frame: at.Int[np.ndarray, " steps"]
    step_end_frame: at.Int[np.ndarray, " steps"]
    step_texts: tuple[str, ...]
    step_arms: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.dataset not in DATASET_NAMES:
            raise ValueError(f"Unknown step table dataset {self.dataset!r}; expected one of {DATASET_NAMES}.")
        num_episodes = self.num_episodes
        for name in ("episode_repo_index", "episode_num_frames", "episode_fps", "episode_caption_index"):
            if len(getattr(self, name)) != num_episodes:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, expected {num_episodes}.")
        num_steps = self.num_steps
        for name in ("step_episode_row", "step_start_frame", "step_end_frame"):
            if len(getattr(self, name)) != num_steps:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, expected {num_steps}.")
        if num_episodes and (self.episode_repo_index.min() < 0 or self.episode_repo_index.max() >= len(self.repo_ids)):
            raise ValueError("episode_repo_index is out of range of repo_ids.")
        if num_episodes and (
            self.episode_caption_index.min() < 0 or self.episode_caption_index.max() >= len(self.captions)
        ):
            raise ValueError("episode_caption_index is out of range of captions.")
        if num_steps:
            if self.step_episode_row.min() < 0 or self.step_episode_row.max() >= num_episodes:
                raise ValueError("step_episode_row is out of range of the episodes.")
            if np.any(np.diff(self.step_episode_row) < 0):
                raise ValueError("Steps must be grouped by episode in episode-row order.")
            if np.any(self.step_start_frame < 0) or np.any(self.step_end_frame <= self.step_start_frame):
                raise ValueError("Every step needs 0 <= start_frame < end_frame.")
            if np.any(self.step_end_frame > self.episode_num_frames[self.step_episode_row]):
                raise ValueError("A step ends after its episode's last frame.")
            same_episode = self.step_episode_row[1:] == self.step_episode_row[:-1]
            if np.any(self.step_start_frame[1:][same_episode] < self.step_end_frame[:-1][same_episode]):
                raise ValueError("Steps of one episode must be in time order and non-overlapping.")
        if np.any(self.episode_fps <= 0) or np.any(self.episode_num_frames <= 0):
            raise ValueError("Episodes need positive fps and frame counts.")
        if self.step_arms is not None:
            if len(self.step_arms) != num_steps:
                raise ValueError(f"step_arms has {len(self.step_arms)} rows, expected {num_steps}.")
            if unknown_arms := set(self.step_arms) - set(STEP_ARMS):
                raise ValueError(f"step_arms holds unknown arms {sorted(unknown_arms)}; expected one of {STEP_ARMS}.")

    @property
    def num_episodes(self) -> int:
        return len(self.episode_index)

    @property
    def num_steps(self) -> int:
        return len(self.step_texts)

    def episode_step_slices(self) -> at.Int[np.ndarray, "episodes 2"]:
        """The first and one-past-last step row of every episode (an empty slice for an unlabelled episode)."""
        bounds = np.zeros((self.num_episodes, 2), dtype=np.int64)
        if self.num_steps:
            rows, first, counts = np.unique(self.step_episode_row, return_index=True, return_counts=True)
            bounds[rows, 0] = first
            bounds[rows, 1] = first + counts
        return bounds

    def summary(self) -> dict[str, Any]:
        """Counts a build manifest records."""
        labelled = np.unique(self.step_episode_row).size
        seconds = float(np.sum((self.step_end_frame - self.step_start_frame) / self.episode_fps[self.step_episode_row]))
        return {
            "dataset": self.dataset,
            "num_repos": len(self.repo_ids),
            "num_episodes": self.num_episodes,
            "num_labelled_episodes": int(labelled),
            "num_steps": self.num_steps,
            "labelled_hours": seconds / 3600.0,
        }

    def digest(self) -> str:
        """A hash of the table's episodes and steps (repositories, episode indices and lengths, step frames and
        texts), which ties a `StepGoals` to the table its goals were written for. The dataset name, captions, frame
        rates and `step_arms` are left out; `with_arm_prefixes` changes the step texts and so the digest."""
        hasher = hashlib.sha256()
        for strings in (self.repo_ids, self.step_texts):
            hasher.update("\x00".join(strings).encode("utf-8"))
        for name in (
            "episode_repo_index",
            "episode_index",
            "episode_num_frames",
            "step_episode_row",
            "step_start_frame",
            "step_end_frame",
        ):
            hasher.update(np.ascontiguousarray(getattr(self, name), dtype=np.int64).tobytes())
        return hasher.hexdigest()

    def with_arm_prefixes(self) -> "StepTable":
        """This table with every step's text led by the arm it describes (see `arm_prefixed_text`)."""
        if self.step_arms is None:
            raise ValueError(f"The {self.dataset} step table has no step_arms to prefix its steps with.")
        return dataclasses.replace(
            self,
            step_texts=tuple(
                arm_prefixed_text(text, arm) for text, arm in zip(self.step_texts, self.step_arms, strict=True)
            ),
        )

    def save(self, path: str) -> None:
        """Write the table as an npz at `path` (local or gs://)."""
        buffer = io.BytesIO()
        np.savez(
            buffer,
            format_version=np.asarray(STEP_TABLE_FORMAT_VERSION),
            dataset=np.asarray(self.dataset),
            repo_ids=np.asarray(self.repo_ids, dtype=np.str_),
            episode_repo_index=np.asarray(self.episode_repo_index, dtype=np.int32),
            episode_index=np.asarray(self.episode_index, dtype=np.int64),
            episode_num_frames=np.asarray(self.episode_num_frames, dtype=np.int32),
            episode_fps=np.asarray(self.episode_fps, dtype=np.float32),
            episode_caption_index=np.asarray(self.episode_caption_index, dtype=np.int32),
            captions=np.asarray(self.captions, dtype=np.str_),
            step_episode_row=np.asarray(self.step_episode_row, dtype=np.int32),
            step_start_frame=np.asarray(self.step_start_frame, dtype=np.int32),
            step_end_frame=np.asarray(self.step_end_frame, dtype=np.int32),
            **_encode_strings("step_texts", self.step_texts),
            **({} if self.step_arms is None else _encode_strings("step_arms", self.step_arms)),
        )
        epath.Path(path).write_bytes(buffer.getvalue())

    @classmethod
    def load(cls, path: str) -> "StepTable":
        """Read a table written by `save`."""
        with np.load(io.BytesIO(epath.Path(path).read_bytes())) as data:
            version = int(data["format_version"])
            if version != STEP_TABLE_FORMAT_VERSION:
                raise ValueError(f"{path} has step table format {version}, expected {STEP_TABLE_FORMAT_VERSION}.")
            return cls(
                dataset=str(data["dataset"]),
                repo_ids=tuple(str(repo_id) for repo_id in data["repo_ids"]),
                episode_repo_index=data["episode_repo_index"],
                episode_index=data["episode_index"],
                episode_num_frames=data["episode_num_frames"],
                episode_fps=data["episode_fps"],
                episode_caption_index=data["episode_caption_index"],
                captions=tuple(str(caption) for caption in data["captions"]),
                step_episode_row=data["step_episode_row"],
                step_start_frame=data["step_start_frame"],
                step_end_frame=data["step_end_frame"],
                step_texts=_decode_strings("step_texts", data),
                step_arms=_decode_strings("step_arms", data) if "step_arms_utf8" in data else None,
            )


def write_manifest(path: str, tables: Sequence[StepTable], extra: dict[str, Any] | None = None) -> None:
    """Record every table's summary (and build details) next to the tables."""
    manifest = {"format_version": STEP_TABLE_FORMAT_VERSION, "tables": [table.summary() for table in tables]}
    if extra:
        manifest.update(extra)
    epath.Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True))


@dataclasses.dataclass(frozen=True)
class StepGoals:
    """Relabelled goals for the steps of one `StepTable`.

    A relabelled goal is an instruction that its step's clip does not carry out: the relabelling run judged it unreached
    from the step's first frame until three seconds after the step's end.
    `BaseLeRobotRlDataset.use_flora_goal_transitions` relabels only samples that start inside the step, so that span
    covers each relabelled transition as long as the prediction video lasts at most three seconds; the span is not
    stored here and nothing checks it. Each goal's kind
    names how it was written (an edit of the step's object, a new goal for the scene, ...): `goal_kind_index` indexes
    `kinds`. Step row `s` of the table owns goal rows `step_goal_offsets[s]` up to but excluding
    `step_goal_offsets[s + 1]`, and a sample starting inside the step takes one of them in place of the step with
    probability `step_relabel_probability[s]`, which is 0 for a step without goals. `step_table_digest` is
    `StepTable.digest()` of the table the goals were written for.
    """

    dataset: str
    step_table_digest: str
    kinds: tuple[str, ...]
    step_goal_offsets: at.Int[np.ndarray, " steps+1"]
    step_relabel_probability: at.Float[np.ndarray, " steps"]
    goal_kind_index: at.Int[np.ndarray, " goals"]
    goal_texts: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.dataset not in DATASET_NAMES:
            raise ValueError(f"Unknown step goals dataset {self.dataset!r}; expected one of {DATASET_NAMES}.")
        num_goals = len(self.goal_texts)
        if len(self.step_goal_offsets) != self.num_steps + 1:
            raise ValueError("step_goal_offsets needs one more row than step_relabel_probability.")
        if self.step_goal_offsets[0] != 0 or self.step_goal_offsets[-1] != num_goals:
            raise ValueError(f"step_goal_offsets must run from 0 to the number of goals ({num_goals}).")
        goals_per_step = np.diff(self.step_goal_offsets)
        if np.any(goals_per_step < 0):
            raise ValueError("step_goal_offsets must be non-decreasing.")
        if len(self.goal_kind_index) != num_goals:
            raise ValueError(f"goal_kind_index has {len(self.goal_kind_index)} rows, expected {num_goals}.")
        if num_goals and (self.goal_kind_index.min() < 0 or self.goal_kind_index.max() >= len(self.kinds)):
            raise ValueError("goal_kind_index is out of range of kinds.")
        if len(self.kinds) > np.iinfo(np.int8).max + 1:
            raise ValueError(f"goal_kind_index is stored as int8, which cannot index {len(self.kinds)} kinds.")
        if any(not text.strip() for text in self.goal_texts):
            raise ValueError("Every goal needs a non-empty text.")
        probability = self.step_relabel_probability
        if np.any(probability < 0) or np.any(probability > 1):
            raise ValueError("step_relabel_probability must lie in [0, 1].")
        if np.any((probability > 0) & (goals_per_step == 0)):
            raise ValueError("A step without goals cannot have a positive relabel probability.")

    @property
    def num_steps(self) -> int:
        return len(self.step_relabel_probability)

    def save(self, path: str) -> None:
        """Write the goals as an npz at `path` (local or gs://)."""
        buffer = io.BytesIO()
        np.savez(
            buffer,
            format_version=np.asarray(STEP_GOALS_FORMAT_VERSION),
            dataset=np.asarray(self.dataset),
            step_table_digest=np.asarray(self.step_table_digest),
            kinds=np.asarray(self.kinds, dtype=np.str_),
            step_goal_offsets=np.asarray(self.step_goal_offsets, dtype=np.int64),
            step_relabel_probability=np.asarray(self.step_relabel_probability, dtype=np.float32),
            goal_kind_index=np.asarray(self.goal_kind_index, dtype=np.int8),
            **_encode_strings("goal_texts", self.goal_texts),
        )
        epath.Path(path).write_bytes(buffer.getvalue())

    @classmethod
    def load(cls, path: str) -> "StepGoals":
        """Read goals written by `save`."""
        with np.load(io.BytesIO(epath.Path(path).read_bytes())) as data:
            version = int(data["format_version"])
            if version != STEP_GOALS_FORMAT_VERSION:
                raise ValueError(f"{path} has step goals format {version}, expected {STEP_GOALS_FORMAT_VERSION}.")
            return cls(
                dataset=str(data["dataset"]),
                step_table_digest=str(data["step_table_digest"]),
                kinds=tuple(str(kind) for kind in data["kinds"]),
                step_goal_offsets=data["step_goal_offsets"],
                step_relabel_probability=data["step_relabel_probability"],
                goal_kind_index=data["goal_kind_index"],
                goal_texts=_decode_strings("goal_texts", data),
            )


def _encode_strings(name: str, strings: Sequence[str]) -> dict[str, np.ndarray]:
    """Many short strings as one UTF-8 byte blob plus offsets, which np.savez stores compactly."""
    encoded = [text.encode("utf-8") for text in strings]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    if encoded:
        offsets[1:] = np.cumsum([len(item) for item in encoded])
    blob = np.frombuffer(b"".join(encoded), dtype=np.uint8)
    return {f"{name}_utf8": blob, f"{name}_offsets": offsets}


def _decode_strings(name: str, data: Mapping[str, np.ndarray]) -> tuple[str, ...]:
    blob = data[f"{name}_utf8"].tobytes()
    offsets = data[f"{name}_offsets"]
    return tuple(blob[offsets[i] : offsets[i + 1]].decode("utf-8") for i in range(len(offsets) - 1))


def _string_at(utf8: at.UInt8[np.ndarray, " bytes"], offsets: at.Int[np.ndarray, " strings+1"], row: int) -> str:
    """String `row` of the strings `_encode_strings` packed."""
    return utf8[offsets[row] : offsets[row + 1]].tobytes().decode("utf-8")


@dataclasses.dataclass(frozen=True)
class EpisodeStepPrompts:
    """The play-by-play steps of some of a loader's episodes, as flat arrays that pickle cheaply into its workers.

    Episodes are keyed by `(ds_idx, episode_position)`, the loader's dataset index and the episode's row in its
    `_episode_boundaries[ds_idx]`, packed as `ds_idx << 32 | episode_position` into the sorted `episode_keys`.
    Episode `e`'s steps are rows `episode_step_slices[e, 0]` up to but excluding `episode_step_slices[e, 1]` of the
    step arrays, in time order, with frames counted from the episode's first frame. The episode captions, when
    packed, are each episode's task (`StepTable.captions`), in `episode_keys` order. `episode_step_prompts` packs the
    relabelled goals (see `StepGoals`) all together or not at all (`has_relabelled_goals`): step row `s` owns rows
    `step_goal_offsets[s]` up to but excluding `step_goal_offsets[s + 1]` of the goal arrays and is relabelled with
    probability `step_relabel_probability[s]`, and `goal_kind_index` indexes `goal_kinds`.
    """

    episode_keys: at.Int[np.ndarray, " episodes"]
    episode_step_slices: at.Int[np.ndarray, "episodes 2"]
    step_start_frame: at.Int[np.ndarray, " steps"]
    step_end_frame: at.Int[np.ndarray, " steps"]
    step_text_utf8: at.UInt8[np.ndarray, " text_bytes"]
    step_text_offsets: at.Int[np.ndarray, " steps+1"]
    episode_caption_utf8: at.UInt8[np.ndarray, " caption_bytes"] | None = None
    episode_caption_offsets: at.Int[np.ndarray, " episodes+1"] | None = None
    goal_kinds: tuple[str, ...] | None = None
    step_goal_offsets: at.Int[np.ndarray, " steps+1"] | None = None
    step_relabel_probability: at.Float[np.ndarray, " steps"] | None = None
    goal_kind_index: at.Int[np.ndarray, " goals"] | None = None
    goal_text_utf8: at.UInt8[np.ndarray, " goal_text_bytes"] | None = None
    goal_text_offsets: at.Int[np.ndarray, " goals+1"] | None = None

    @property
    def has_episode_captions(self) -> bool:
        return self.episode_caption_offsets is not None

    @property
    def has_relabelled_goals(self) -> bool:
        return self.step_goal_offsets is not None

    def _episode_row(self, ds_idx: int, episode_position: int) -> int | None:
        key = _episode_key(ds_idx, episode_position)
        episode = int(np.searchsorted(self.episode_keys, key))
        if episode == len(self.episode_keys) or self.episode_keys[episode] != key:
            return None
        return episode

    def labels_episode(self, ds_idx: int, episode_position: int) -> bool:
        """Whether these steps label the episode."""
        return self._episode_row(ds_idx, episode_position) is not None

    def episode_caption(self, ds_idx: int, episode_position: int) -> str | None:
        """The task caption of a labelled episode, or None if the episode is unlabelled."""
        if self.episode_caption_utf8 is None or self.episode_caption_offsets is None:
            raise ValueError("These step prompts were packed without episode captions.")
        episode = self._episode_row(ds_idx, episode_position)
        if episode is None:
            return None
        return _string_at(self.episode_caption_utf8, self.episode_caption_offsets, episode)

    def _usable_steps(self, episode: int, usable: Callable[[str], bool]) -> list[int]:
        """The rows of `episode`'s steps whose text is non-empty and `usable`, in time order."""
        first_step, end_step = (int(row) for row in self.episode_step_slices[episode])
        return [row for row in range(first_step, end_step) if (text := self._text(row)) and usable(text)]

    def now_and_next_steps(
        self, ds_idx: int, episode_position: int, frame: int, usable: Callable[[str], bool]
    ) -> tuple[str | None, str | None] | None:
        """The step `frame` (episode-relative) works toward and the step after it, None where there is none; None if
        the episode is unlabelled.

        Only steps whose text is non-empty and `usable` count. The step worked toward is the one covering `frame`, or,
        before the first step, between steps or in an unusable step, the next one to start; it is the step whose end
        `episode_step_end_frames` (given the same `usable`) makes `frame`'s value target. After the last step there
        is none.
        """
        rows = self.now_and_next_step_rows(ds_idx, episode_position, frame, usable)
        if rows is None:
            return None
        now_text, next_text = (None if row is None else self._text(row) for row in rows)
        return now_text, next_text

    def now_and_next_step_rows(
        self, ds_idx: int, episode_position: int, frame: int, usable: Callable[[str], bool]
    ) -> tuple[int | None, int | None] | None:
        """The step-array rows of the step `frame` works toward and of the step after it (see `now_and_next_steps`),
        None where there is none; None if the episode is unlabelled."""
        episode = self._episode_row(ds_idx, episode_position)
        if episode is None:
            return None
        remaining = [row for row in self._usable_steps(episode, usable) if frame < self.step_end_frame[row]]
        return (remaining[0] if remaining else None, remaining[1] if len(remaining) > 1 else None)

    def relabelled_goals(self, step_row: int) -> list[tuple[str, str]]:
        """The relabelled goals of the step at `step_row`, as (kind, text) pairs; needs packed goals."""
        if (
            self.goal_kinds is None
            or self.step_goal_offsets is None
            or self.goal_kind_index is None
            or self.goal_text_utf8 is None
            or self.goal_text_offsets is None
        ):
            raise ValueError("These step prompts were packed without relabelled goals.")
        return [
            (
                self.goal_kinds[int(self.goal_kind_index[goal])],
                _string_at(self.goal_text_utf8, self.goal_text_offsets, goal),
            )
            for goal in range(int(self.step_goal_offsets[step_row]), int(self.step_goal_offsets[step_row + 1]))
        ]

    def current_and_next_steps(
        self, ds_idx: int, episode_position: int, frame: int, usable: Callable[[str], bool]
    ) -> tuple[str | None, str | None] | None:
        """The step covering `frame` (episode-relative) and the first step after it, None where there is none; None
        if the episode is unlabelled. This is the rule `DataConfig.now_next_step_rule="covering_step_only"` selects.

        Only steps whose text is non-empty and `usable` count: an unusable step covering `frame` leaves no current
        step, and the next step is the first usable one after it. Before the first step and between steps there is no
        current step, and the next step is the first usable one starting after `frame`.
        """
        episode = self._episode_row(ds_idx, episode_position)
        if episode is None:
            return None
        first_step, end_step = (int(row) for row in self.episode_step_slices[episode])
        step = first_step + int(np.searchsorted(self.step_start_frame[first_step:end_step], frame, side="right")) - 1
        current = None
        if step >= first_step and frame < self.step_end_frame[step]:
            text = self._text(step)
            current = text if text and usable(text) else None
        following = (self._text(row) for row in range(step + 1, end_step))
        return current, next((text for text in following if text and usable(text)), None)

    def episode_step_end_frames(
        self, ds_idx: int, episode_position: int, usable: Callable[[str], bool]
    ) -> at.Int[np.ndarray, " steps"] | None:
        """The ends (episode-relative, exclusive) of the episode's steps whose text is non-empty and `usable`, in
        time order; None if the episode is unlabelled."""
        episode = self._episode_row(ds_idx, episode_position)
        if episode is None:
            return None
        return np.asarray([self.step_end_frame[row] for row in self._usable_steps(episode, usable)], dtype=np.int64)

    def episode_prompts(
        self, ds_idx: int, episode_position: int, frames: at.Int[np.ndarray, " frames"]
    ) -> list[str] | None:
        """The step text covering each of `frames` (episode-relative), "" between steps; None if unlabelled."""
        episode = self._episode_row(ds_idx, episode_position)
        if episode is None:
            return None
        first_step, end_step = (int(row) for row in self.episode_step_slices[episode])
        starts = self.step_start_frame[first_step:end_step]
        ends = self.step_end_frame[first_step:end_step]
        steps = np.searchsorted(starts, frames, side="right") - 1
        covered = (steps >= 0) & (frames < ends[np.maximum(steps, 0)])
        return [
            self._text(first_step + int(step)) if inside else "" for step, inside in zip(steps, covered, strict=True)
        ]

    def _text(self, step_row: int) -> str:
        return _string_at(self.step_text_utf8, self.step_text_offsets, step_row)


def _episode_key(ds_idx: int, episode_position: int) -> int:
    # Loaders unpack `ds_idx` from an int32 index array; on numpy 2 `np.int32(d) << 32` stays int32 and wraps to 0,
    # which would alias every repository's episode p onto repository 0's.
    return (int(ds_idx) << 32) | int(episode_position)


def episode_step_prompts(
    table: StepTable,
    *,
    repo_ids: Sequence[str],
    sorted_episode_indices: Sequence[at.Int[np.ndarray, " _dataset_episodes"]],
    episode_boundaries: Sequence[at.Int[np.ndarray, "_dataset_episodes 2"]],
    episode_positions: Sequence[at.Int[np.ndarray, " _kept_episodes"]],
    episode_captions: bool = False,
    step_goals: StepGoals | None = None,
) -> EpisodeStepPrompts:
    """The steps of `table` for the given episodes of a loader whose dataset `ds_idx` is repository `repo_ids[ds_idx]`.

    Per dataset, `sorted_episode_indices` maps positional episode ranks to LeRobot episode indices,
    `episode_boundaries` gives each rank's `[start, end)` rows, and `episode_positions` lists the ranks to keep.
    An episode the table does not label is left out and counted in the log. An episode whose length differs from the
    table's is an error: its steps would land on the wrong frames. Step texts are stripped of surrounding whitespace,
    so a step whose text is blank reads as a gap between steps. `episode_captions` also packs each kept episode's
    caption, and `step_goals` the relabelled goals of the kept steps; goals written for another table are an error.
    """
    if step_goals is not None and (
        step_goals.dataset != table.dataset
        or step_goals.num_steps != table.num_steps
        or step_goals.step_table_digest != table.digest()
    ):
        raise ValueError(
            f"The {step_goals.dataset} step goals were written for another step table than this {table.dataset} one "
            f"(digest {step_goals.step_table_digest[:12]} against {table.digest()[:12]}, {step_goals.num_steps} "
            f"against {table.num_steps} steps); rebuild the goals against this table."
        )
    row_of_episode = {
        (table.repo_ids[repo], int(episode)): row
        for row, (repo, episode) in enumerate(
            zip(table.episode_repo_index.tolist(), table.episode_index.tolist(), strict=True)
        )
    }
    table_step_slices = table.episode_step_slices()
    keys, kept_rows = [], []
    num_unlabelled = 0
    mismatched_episodes = []
    for ds_idx, repo_id in enumerate(repo_ids):
        for episode_position in np.unique(episode_positions[ds_idx]).tolist():
            episode_index = int(sorted_episode_indices[ds_idx][episode_position])
            row = row_of_episode.get((repo_id, episode_index))
            if row is None or table_step_slices[row, 0] == table_step_slices[row, 1]:
                num_unlabelled += 1
                continue
            start, end = (int(frame) for frame in episode_boundaries[ds_idx][episode_position])
            if end - start != int(table.episode_num_frames[row]):
                mismatched_episodes.append((repo_id, episode_index, end - start))
                continue
            # Datasets and their unique positions are visited in ascending order, so `keys` comes out sorted, as
            # `EpisodeStepPrompts` requires.
            keys.append(_episode_key(ds_idx, episode_position))
            kept_rows.append(row)
    if mismatched_episodes:
        repo_id, episode_index, num_frames = mismatched_episodes[0]
        raise ValueError(
            f"{len(mismatched_episodes)} episodes differ in length from the {table.dataset} step table, e.g. "
            f"{repo_id} episode {episode_index} with {num_frames} frames; rebuild the table against this data."
        )
    logging.info("%s step table: %d episodes labelled, %d unlabelled.", table.dataset, len(kept_rows), num_unlabelled)
    kept_step_slices = table_step_slices[kept_rows]
    counts = kept_step_slices[:, 1] - kept_step_slices[:, 0]
    ends = np.cumsum(counts)
    all_steps = (
        np.concatenate([np.arange(first, end) for first, end in kept_step_slices.tolist()])
        if kept_rows
        else np.zeros(0, dtype=np.int64)
    )
    caption_arrays = (
        _encode_strings(
            "episode_caption", [table.captions[table.episode_caption_index[row]].strip() for row in kept_rows]
        )
        if episode_captions
        else {}
    )
    goal_arrays: dict[str, np.ndarray | tuple[str, ...]] = {}
    if step_goals is not None:
        table_goal_offsets = step_goals.step_goal_offsets
        kept_goals = np.concatenate(
            [
                np.zeros(0, dtype=np.int64),
                *(np.arange(table_goal_offsets[step], table_goal_offsets[step + 1]) for step in all_steps.tolist()),
            ]
        )
        kept_goals_per_step = np.diff(table_goal_offsets)[all_steps]
        goal_arrays = {
            "goal_kinds": step_goals.kinds,
            "step_goal_offsets": np.concatenate([[0], np.cumsum(kept_goals_per_step)]).astype(np.int64),
            "step_relabel_probability": step_goals.step_relabel_probability[all_steps].astype(np.float32),
            "goal_kind_index": step_goals.goal_kind_index[kept_goals].astype(np.int8),
            **_encode_strings("goal_text", [step_goals.goal_texts[goal].strip() for goal in kept_goals.tolist()]),
        }
    return EpisodeStepPrompts(
        episode_keys=np.asarray(keys, dtype=np.int64),
        episode_step_slices=np.stack([ends - counts, ends], axis=1),
        step_start_frame=table.step_start_frame[all_steps].astype(np.int32),
        step_end_frame=table.step_end_frame[all_steps].astype(np.int32),
        **_encode_strings("step_text", [table.step_texts[step].strip() for step in all_steps.tolist()]),
        **caption_arrays,
        **goal_arrays,
    )
