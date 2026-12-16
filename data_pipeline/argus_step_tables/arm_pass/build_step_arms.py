"""Add a `step_arms` column to an Argus step table from the raw Sol outputs.

For every labelled episode of the table, the raw timeline rows (each naming its arm) are flattened with the same rule
that wrote the table's dense steps; when the flattened steps reproduce the table's steps exactly, each step takes its
piece's arm. Otherwise the step texts are aligned in order (difflib) and only matched steps get an arm; the rest stay
"" (unknown). The original arrays are copied unchanged.

Run in the training environment, with local paths. Supply one dataset's Sol output directories in preference
order, containing episode_<stem>.json files. Use the matching <dataset>_episodes.json generated under
--meta-cache-dir by scripts/build_argus_step_tables.py for ABC (UUID stems) and AgiBot Beta (repack stems).
Molmo YAM and AgiBot World 2026 use their episode identifiers directly and need no mapping.

Usage: build_step_arms.py --table T.npz --dataset agibot_beta --raw-dirs RUN1 RUN2 --out OUT.npz
       --episodes-json CACHE/agibot_beta_episodes.json --manifest M.json

Review the manifest for unknown arms, missing raw answers and approximate alignments before training.
A positive --limit writes a development subset of the arm labels only.
"""

import argparse
import collections
import dataclasses
import difflib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys

from optimist_data.argus_step_tables import StepTable

MAX_TEXT_CHARACTERS = 160
ARMS = ("left", "right")
DATASETS = ("molmo_yam", "agibot_beta", "agibot_world", "abc")


def row_text(action: str, object_phrase: str | None) -> str:
    action = " ".join(action.split())
    object_phrase = " ".join(object_phrase.split()) if object_phrase else ""
    names_object = re.search(rf"\b{re.escape(object_phrase)}\b", action, flags=re.IGNORECASE) is not None
    suffix = f" ({object_phrase})" if object_phrase and not names_object else ""
    if len(action) + len(suffix) > MAX_TEXT_CHARACTERS:
        action = action[: max(MAX_TEXT_CHARACTERS - len(suffix), 0)].rstrip()
    return (action + suffix)[:MAX_TEXT_CHARACTERS]


def timeline_rows(answer: dict) -> list[tuple[float, float, str, str]]:
    labels = answer["labels"]
    rows = []
    for row in labels["timeline"]:
        start_s, end_s, action = row.get("start_s"), row.get("end_s"), row.get("action")
        if start_s is None or end_s is None or end_s <= start_s or not isinstance(action, str) or not action.strip():
            continue
        if row.get("arm") not in (*ARMS, "both"):
            continue
        obj = row.get("object") if isinstance(row.get("object"), str) else None
        rows.append((float(start_s), float(end_s), row["arm"], row_text(action, obj)))
    return rows


def flattened_pieces(rows):
    tracks = {arm: sorted((r for r in rows if r[2] in (arm, "both")), key=lambda r: (r[0], r[1])) for arm in ARMS}
    boundaries = sorted({t for r in rows for t in (r[0], r[1])})
    pieces = []
    for piece_start, piece_end in itertools.pairwise(boundaries):
        texts = {}
        for arm, track in tracks.items():
            covering = [r for r in track if r[0] <= piece_start and r[1] >= piece_end]
            if covering:
                texts[arm] = max(enumerate(covering), key=lambda item: (item[1][0], item[0]))[1][3]
        if not texts:
            continue
        if len(texts) == 1 or texts["left"] == texts["right"]:
            text = next(iter(texts.values()))
        else:
            text = f"left arm: {texts['left']}; right arm: {texts['right']}"
        pieces.append((piece_start, piece_end, text, next(iter(texts)) if len(texts) == 1 else "both"))
    return pieces


def to_frame(time_s: float, fps: float, num_frames: int) -> int:
    frame = min(max(math.floor(time_s * fps + 0.5), 0), num_frames)
    return num_frames if frame >= num_frames - 1 else frame


def steps_in_frames(rows, fps: float, num_frames: int, scale: float = 1.0):
    steps = []
    for start_s, end_s, text, arm in flattened_pieces(rows):
        start_frame, end_frame = to_frame(start_s * scale, fps, num_frames), to_frame(end_s * scale, fps, num_frames)
        if end_frame <= start_frame:
            continue
        if steps and steps[-1][1] == start_frame and steps[-1][2] == text:
            # The table merged touching equal texts regardless of arm; keep the longer piece's arm, "both" on a tie.
            prev = steps[-1]
            prev_len, this_len = prev[1] - prev[0], end_frame - start_frame
            merged_arm = (
                prev[3] if prev_len > this_len else arm if this_len > prev_len else ("both" if prev[3] != arm else arm)
            )
            steps[-1] = (prev[0], end_frame, text, merged_arm)
        else:
            steps.append((start_frame, end_frame, text, arm))
    return steps


def raw_name(dataset: str, repo: str, episode_index: int, stems: dict | None) -> str:
    """The raw Sol output file of an episode; with `stems` ("repo/index" -> Argus stem) it is `episode_<stem>.json`."""
    if dataset in {"abc", "agibot_beta"}:
        key = f"{repo}/{episode_index}"
        if stems is None or key not in stems:
            raise ValueError(f"Missing raw episode mapping for {key}")
        return f"episode_{stems[key]}.json"
    if dataset == "molmo_yam":
        return f"episode_{episode_index:06d}.json"
    if dataset == "agibot_world":
        return f"episode_agibot26_{repo.removeprefix('agibot_')}_{episode_index:06d}.json"
    raise ValueError(dataset)


def index_raw(raw_dirs):
    """name -> list of paths, in the order of `raw_dirs` (first is preferred)."""
    index = collections.defaultdict(list)
    for d in raw_dirs:
        if not Path(d).is_dir():
            raise FileNotFoundError(f"Missing raw answer directory: {d}")
        for root, directories, files in os.walk(d):
            directories.sort()
            for f in sorted(files):
                if f.endswith(".json") and f.startswith("episode_"):
                    index[f].append(os.path.join(root, f))
    return index


def arms_for_episode(table_steps, candidates, fps, num_frames, scale):
    """(arms, how) for the table's steps of one episode from the candidate raw files."""
    texts = [t for _, _, t in table_steps]
    best = None
    for path in candidates:
        try:
            with open(path) as f:
                answer = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(answer, dict) or not answer.get("parse_ok", True):
            continue
        labels = answer.get("labels")
        if not isinstance(labels, dict) or not isinstance(labels.get("timeline"), list):
            continue
        steps = steps_in_frames(timeline_rows(answer), fps, num_frames, scale)
        if [(s, e, t) for s, e, t, _ in steps] == table_steps:
            return [a for _, _, _, a in steps], "exact"
        # Text-order alignment: arms for steps whose text sequence matches a run of flattened pieces.
        piece_texts = [t for _, _, t, _ in steps]
        arms = [""] * len(texts)
        matched = 0
        for block in difflib.SequenceMatcher(None, texts, piece_texts, autojunk=False).get_matching_blocks():
            for k in range(block.size):
                arms[block.a + k] = steps[block.b + k][3]
                matched += 1
        if best is None or matched > best[1]:
            best = (arms, matched)
    if best is None:
        return [""] * len(texts), "missing"
    arms, matched = best
    return arms, "aligned" if matched == len(texts) else ("partial" if matched else "unaligned")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--raw-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--episodes-json")
    ap.add_argument("--limit", type=int, default=0, help="only the first N labelled episodes with a raw file (dev)")
    args = ap.parse_args()

    needs_map = args.dataset in {"abc", "agibot_beta"}
    if needs_map != bool(args.episodes_json):
        ap.error("--episodes-json is required for agibot_beta and abc and unused for the other datasets")
    if args.limit < 0:
        ap.error("--limit cannot be negative")
    paths = [args.table, args.out, args.manifest]
    if args.episodes_json:
        paths.append(args.episodes_json)
    if len({Path(path).resolve() for path in paths}) != len(paths):
        ap.error("Table, episode map, output and manifest paths must be distinct")
    table = StepTable.load(args.table)
    if table.dataset != args.dataset:
        raise ValueError(f"Expected a {args.dataset} table, got {table.dataset}")
    if table.step_arms is not None:
        raise ValueError("Input already has step_arms. Supply the original unannotated table.")
    stems = None
    if args.episodes_json:
        stems = json.loads(Path(args.episodes_json).read_text())
        if (
            not isinstance(stems, dict)
            or any(not isinstance(value, str) or not value.strip() for value in stems.values())
            or len(set(stems.values())) != len(stems)
        ):
            raise ValueError("Each mapped episode needs one distinct raw filename stem")
    raw = index_raw(args.raw_dirs)
    print(f"raw files indexed: {len(raw)} names from {args.raw_dirs}", file=sys.stderr)

    step_arms = [""] * table.num_steps
    how_counts = collections.Counter()
    arm_counts = collections.Counter()
    examples = collections.defaultdict(list)
    done = 0
    for e, (s0, s1) in enumerate(table.episode_step_slices()):
        if s0 == s1:
            how_counts["unlabelled"] += 1
            continue
        repo = table.repo_ids[table.episode_repo_index[e]]
        idx = int(table.episode_index[e])
        name = raw_name(args.dataset, repo, idx, stems)
        candidates = raw.get(name, [])
        if not candidates:
            how_counts["no_raw_file"] += 1
            continue
        table_steps = [
            (int(table.step_start_frame[i]), int(table.step_end_frame[i]), table.step_texts[i]) for i in range(s0, s1)
        ]
        fps = float(table.episode_fps[e])
        num_frames = int(table.episode_num_frames[e])
        arms, how = arms_for_episode(table_steps, candidates, fps, num_frames, 1.0)
        how_counts[how] += 1
        if len(examples[how]) < 3:
            examples[how].append(f"{repo}/{idx}")
        for i, a in zip(range(s0, s1), arms, strict=True):
            step_arms[i] = a
            arm_counts[a] += 1
        done += 1
        if args.limit and done >= args.limit:
            break
        if done % 2000 == 0:
            print(f"{done} episodes: {dict(how_counts)}", file=sys.stderr)

    if not any(step_arms):
        raise ValueError(f"No arm labels matched {args.dataset}. Check the raw directories and episode mapping.")
    result = dataclasses.replace(table, step_arms=tuple(step_arms))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    result.save(args.out)
    total_steps = sum(arm_counts.values())
    manifest = {
        "dataset": args.dataset,
        "source_table": args.table,
        "raw_dirs": args.raw_dirs,
        "episodes_json": args.episodes_json,
        "limit": args.limit,
        "total_steps": table.num_steps,
        "steps_without_arm": step_arms.count(""),
        "episodes": dict(how_counts),
        "steps_with_arm_lookup": total_steps,
        "step_arm_share": {a: round(c / total_steps, 4) for a, c in arm_counts.items()} if total_steps else {},
        "examples": dict(examples),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
