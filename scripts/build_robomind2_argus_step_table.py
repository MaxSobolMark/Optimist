# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Build the RoboMIND 2.0 step table (see `optimist_data.argus_step_tables`) from its Argus answers.

Argus answered every episode of the RoboMIND 2.0 training copy (`gs://YOUR-EU-DATA/lerobot/robomind2_v2`), one unit
directory per episode under the answers directory:

    <setup>__<repo>__episode_<N>/answer.json    the Argus answer (its `timeline` holds the timed motor rows)
    <setup>__<repo>__episode_<N>/meta.json      the request: `timesteps` sampled, in seconds from frame 0
    <setup>__<repo>__episode_<N>/source.json    the model that answered (missing on the earliest Gemini answers)

The requests were made from the training copy's own episodes, so `<repo>` is the training dataset's directory under
`<root>/<setup>` (also its repo id in the RoboMIND 2.0 loader) and `N` its episode index. Argus time 0 is the episode's
first frame and a time t lies at frame t * fps on the dataset's declared fps; a unit whose last sampled time differs
from the episode's last frame by more than `MAX_LENGTH_MISMATCH_FRAMES` stops the build, since its steps would land on
the wrong frames.

The step texts follow the rule that wrote the `argus:sol61:dense` motor steps of the other Argus tables:
- each timeline row's text is its action plus " (<object>)" unless the object already appears in the action as whole
  words, capped at `MAX_TEXT_CHARACTERS` (an over-long action is cut);
- rows go on one track per arm, "both" rows on both, idle rows included;
- time is cut at every row boundary of either track: a piece covered by one arm takes that arm's text, a piece covered
  by both takes "left arm: <left>; right arm: <right>" (the text once when the two are equal), and an uncovered piece
  gets no step; where one arm's rows overlap, the latest-starting row wins. Each piece's arm (`StepTable.step_arms`) is
  the arm whose rows cover it, "both" where both arms' rows do;
- seconds become frames by rounding half up, clipped to the episode, with a boundary on the last frame moved to the
  episode's end; empty pieces are dropped and touching pieces with equal text and arm merged.
Rows without a positive duration are skipped. Each episode's caption is its training task string.

Writes `robomind2.npz` and `robomind2_manifest.json` (counts per setup and per answering model, step coverage) to the
output directory.

Usage (copy the answers without their event logs first; the build reads ~27k units):
    gcloud storage rsync -r -x '.*events\\.jsonl$|.*timing\\.json$' gs://YOUR-EU-DATA/argus/robomind2_v2/answers/ <dir>
    uv run scripts/build_robomind2_argus_step_table.py --answers-dir <dir> --output-dir <dir>
"""

import argparse
import collections
import dataclasses
import itertools
import json
import logging
import math
import re

import etils.epath as epath
import numpy as np

import optimist_data.argus_step_tables as argus_step_tables

MAX_LENGTH_MISMATCH_FRAMES = 1
MAX_TEXT_CHARACTERS = 160
DEFAULT_ROOT = "gs://YOUR-EU-DATA/lerobot/robomind2_v2"
SETUPS = ("agilex", "agilex_mobile", "franka")
# The answers predating `source.json` were all Gemini at medium effort.
UNRECORDED_MODEL = "arkenos/platform/google/gemini-4-argon (unrecorded)"
_UNIT_PATTERN = re.compile(r"^(?:agilex|agilex_mobile|franka)__RoboMIND2_.+__episode_\d{6}$")
_ARMS = ("left", "right")


@dataclasses.dataclass(frozen=True)
class TrainingEpisode:
    setup: str
    repo_id: str
    episode_index: int
    num_frames: int
    fps: float
    caption: str


@dataclasses.dataclass(frozen=True)
class TimelineRow:
    start_s: float
    end_s: float
    arm: str
    text: str


def task_caption(task: str) -> str:
    """An episode's caption: its task string up to the first " | " (as `argus_step_tables.StepTable` documents)."""
    return task.split(" | ", maxsplit=1)[0]


def read_jsonl(path: epath.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def training_episodes(root: str) -> dict[str, TrainingEpisode]:
    """Every episode of the training copy under `root`, keyed by its Argus unit name."""
    episodes = {}
    for setup in SETUPS:
        for dataset_dir in sorted((epath.Path(root) / setup).iterdir(), key=lambda path: path.name):
            if not (dataset_dir / "meta" / "info.json").exists():
                continue
            fps = float(json.loads((dataset_dir / "meta" / "info.json").read_text())["fps"])
            for row in read_jsonl(dataset_dir / "meta" / "episodes.jsonl"):
                if not math.isclose(float(row["fps"]), fps, abs_tol=1e-6):
                    raise ValueError(
                        f"{dataset_dir.name} episode {row['episode_index']} runs at {row['fps']} fps, the dataset at "
                        f"{fps}."
                    )
                (task,) = row["tasks"]
                unit = f"{setup}__{dataset_dir.name}__episode_{row['episode_index']:06d}"
                episodes[unit] = TrainingEpisode(
                    setup, dataset_dir.name, row["episode_index"], row["length"], fps, task_caption(task)
                )
    return episodes


def row_text(action: str, object_phrase: str | None) -> str:
    """A timeline row's text: the action plus " (<object>)" unless the action already names the object."""
    action = " ".join(action.split())
    object_phrase = " ".join(object_phrase.split()) if object_phrase else ""
    names_object = re.search(rf"\b{re.escape(object_phrase)}\b", action, flags=re.IGNORECASE) is not None
    suffix = f" ({object_phrase})" if object_phrase and not names_object else ""
    if len(action) + len(suffix) > MAX_TEXT_CHARACTERS:
        action = action[: max(MAX_TEXT_CHARACTERS - len(suffix), 0)].rstrip()
    return (action + suffix)[:MAX_TEXT_CHARACTERS]


def timeline_rows(answer: dict) -> tuple[list[TimelineRow], int]:
    """The answer's timeline rows with a positive duration and an action, and the number of other rows."""
    columns = answer["timeline_columns"]
    rows = []
    num_skipped = 0
    for values in answer["timeline"]:
        row = dict(zip(columns, values, strict=True))
        start_s, end_s, action = row["start_s"], row["end_s"], row["action"]
        if start_s is None or end_s is None or end_s <= start_s or not isinstance(action, str) or not action.strip():
            num_skipped += 1
            continue
        if row["arm"] not in (*_ARMS, "both"):
            raise ValueError(f"Timeline row {row} names no arm.")
        object_phrase = row["object"] if isinstance(row["object"], str) else None
        rows.append(TimelineRow(float(start_s), float(end_s), row["arm"], row_text(action, object_phrase)))
    return rows, num_skipped


def flattened_pieces(rows: list[TimelineRow]) -> list[tuple[float, float, str, str]]:
    """`(start_s, end_s, text, arm)` of the time pieces between row boundaries that either arm's rows cover."""
    tracks = {
        arm: sorted((row for row in rows if row.arm in (arm, "both")), key=lambda row: (row.start_s, row.end_s))
        for arm in _ARMS
    }
    boundaries = sorted({time for row in rows for time in (row.start_s, row.end_s)})
    pieces = []
    for piece_start, piece_end in itertools.pairwise(boundaries):
        texts = {}
        for arm, track in tracks.items():
            covering = [row for row in track if row.start_s <= piece_start and row.end_s >= piece_end]
            if covering:
                texts[arm] = max(enumerate(covering), key=lambda item: (item[1].start_s, item[0]))[1].text
        if not texts:
            continue
        if len(texts) == 1 or texts["left"] == texts["right"]:
            text = next(iter(texts.values()))
        else:
            text = f"left arm: {texts['left']}; right arm: {texts['right']}"
        arm = next(iter(texts)) if len(texts) == 1 else "both"
        pieces.append((piece_start, piece_end, text, arm))
    return pieces


def to_frame(time_s: float, fps: float, num_frames: int) -> int:
    """The frame of `time_s`, rounded half up and clipped to the episode; the last frame maps to the episode's end."""
    frame = min(max(math.floor(time_s * fps + 0.5), 0), num_frames)
    return num_frames if frame >= num_frames - 1 else frame


def steps_in_frames(rows: list[TimelineRow], fps: float, num_frames: int) -> list[tuple[int, int, str, str]]:
    """`(start_frame, end_frame, text, arm)` of an episode's motor steps, in time order and non-overlapping."""
    steps: list[tuple[int, int, str, str]] = []
    for start_s, end_s, text, arm in flattened_pieces(rows):
        start_frame, end_frame = to_frame(start_s, fps, num_frames), to_frame(end_s, fps, num_frames)
        if end_frame <= start_frame:
            continue
        if steps and steps[-1][1:] == (start_frame, text, arm):
            steps[-1] = (steps[-1][0], end_frame, text, arm)
        else:
            steps.append((start_frame, end_frame, text, arm))
    return steps


def build_table(
    units: dict[str, tuple[dict, dict]], episodes: dict[str, TrainingEpisode]
) -> tuple[argus_step_tables.StepTable, dict]:
    """The step table of `units` (unit name -> (answer, request meta)), each naming an episode of `episodes` of its
    length, and the build's counts."""
    unmatched = sorted(set(units) - set(episodes))
    if unmatched:
        raise ValueError(f"{len(unmatched)} Argus units name no training episode, e.g. {unmatched[:3]}.")
    rows = []
    mismatched = []
    without_steps = []
    num_skipped_rows = 0
    for unit, (answer, request) in sorted(units.items()):
        episode = episodes[unit]
        last_sampled_frame = request["timesteps"][-1] * episode.fps
        if abs(last_sampled_frame - (episode.num_frames - 1)) > MAX_LENGTH_MISMATCH_FRAMES:
            mismatched.append((unit, round(last_sampled_frame, 1), episode.num_frames - 1))
            continue
        timeline, num_skipped = timeline_rows(answer)
        num_skipped_rows += num_skipped
        steps = steps_in_frames(timeline, episode.fps, episode.num_frames)
        if not steps:
            without_steps.append(unit)
            continue
        rows.append((episode, steps))
    if mismatched:
        raise ValueError(
            f"{len(mismatched)} Argus units differ in length from their training episode, e.g. (unit, last sampled "
            f"frame, last training frame) {mismatched[:3]}."
        )
    rows.sort(key=lambda row: (row[0].repo_id, row[0].episode_index))
    repo_ids = tuple(sorted({episode.repo_id for episode, _ in rows}))
    captions = tuple(sorted({episode.caption for episode, _ in rows}))
    repo_position = {repo_id: position for position, repo_id in enumerate(repo_ids)}
    caption_position = {caption: position for position, caption in enumerate(captions)}
    step_episode_row = [row for row, (_, steps) in enumerate(rows) for _ in steps]
    flat_steps = [step for _, steps in rows for step in steps]
    table = argus_step_tables.StepTable(
        dataset="robomind2",
        repo_ids=repo_ids,
        episode_repo_index=np.array([repo_position[episode.repo_id] for episode, _ in rows], dtype=np.int32),
        episode_index=np.array([episode.episode_index for episode, _ in rows], dtype=np.int64),
        episode_num_frames=np.array([episode.num_frames for episode, _ in rows], dtype=np.int32),
        episode_fps=np.array([episode.fps for episode, _ in rows], dtype=np.float32),
        episode_caption_index=np.array([caption_position[episode.caption] for episode, _ in rows], dtype=np.int32),
        captions=captions,
        step_episode_row=np.array(step_episode_row, dtype=np.int32),
        step_start_frame=np.array([start for start, _, _, _ in flat_steps], dtype=np.int32),
        step_end_frame=np.array([end for _, end, _, _ in flat_steps], dtype=np.int32),
        step_texts=tuple(text for _, _, text, _ in flat_steps),
        step_arms=tuple(arm for _, _, _, arm in flat_steps),
    )
    counts = {
        "training_episodes": len(episodes),
        "argus_units": len(units),
        "units_without_steps": without_steps,
        "skipped_timeline_rows": num_skipped_rows,
    }
    return table, counts


def coverage(table: argus_step_tables.StepTable) -> dict:
    """Hours, step durations and the share of labelled episode time that steps cover."""
    step_seconds = (table.step_end_frame - table.step_start_frame) / table.episode_fps[table.step_episode_row]
    episode_seconds = table.episode_num_frames / table.episode_fps
    return {
        "labelled_episodes": table.num_episodes,
        "steps": table.num_steps,
        "labelled_hours": float(episode_seconds.sum() / 3600),
        "median_step_seconds": float(np.median(step_seconds)),
        "mean_step_seconds": float(np.mean(step_seconds)),
        "covered_fraction_of_labelled_episode_time": float(step_seconds.sum() / episode_seconds.sum()),
    }


def read_units(answers_dir: epath.Path) -> tuple[dict[str, tuple[dict, dict]], dict[str, str]]:
    """Every unit's (answer, request meta) and answering model, keyed by unit name."""
    units = {}
    models = {}
    for unit_dir in sorted(answers_dir.iterdir(), key=lambda path: path.name):
        if unit_dir.name.startswith("_"):
            continue
        if _UNIT_PATTERN.match(unit_dir.name) is None:
            raise ValueError(f"Unexpected Argus unit directory {unit_dir.name!r}.")
        answer = json.loads((unit_dir / "answer.json").read_text())
        request = json.loads((unit_dir / "meta.json").read_text())
        source_path = unit_dir / "source.json"
        models[unit_dir.name] = (
            json.loads(source_path.read_text())["model"] if source_path.exists() else UNRECORDED_MODEL
        )
        units[unit_dir.name] = (answer, request)
    return units, models


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers-dir", required=True, help="Directory of the Argus unit directories.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--robomind2-root", default=DEFAULT_ROOT)
    args = parser.parse_args()

    episodes = training_episodes(args.robomind2_root)
    units, models = read_units(epath.Path(args.answers_dir))
    table, counts = build_table(units, episodes)
    output_dir = epath.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.save(str(output_dir / "robomind2.npz"))
    labelled_units = set(units) - set(counts["units_without_steps"])
    setups = collections.Counter(episode.setup for episode in episodes.values())
    labelled_setups = collections.Counter(episodes[unit].setup for unit in labelled_units)
    manifest = {
        "dataset": "robomind2",
        "argus_source": "argus:robomind2_v2:dense",
        "answers": args.answers_dir,
        "training_copy": args.robomind2_root,
        "builder": "scripts/build_robomind2_argus_step_table.py",
        "text_rule": "argus:sol61:dense (see the builder's docstring)",
        "models": dict(collections.Counter(models[unit] for unit in labelled_units).most_common()),
        "episodes_per_setup": {
            setup: {"training": setups[setup], "labelled": labelled_setups[setup]} for setup in SETUPS
        },
        "unlabelled_training_episodes": len(episodes) - len(labelled_units),
        **counts,
        **coverage(table),
    }
    (output_dir / "robomind2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logging.info("robomind2: %s", json.dumps({key: value for key, value in manifest.items() if key != "models"}))


if __name__ == "__main__":
    main()
