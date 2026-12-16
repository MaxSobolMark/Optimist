"""Search the step tables the policy trained on, so the planner can word commands as training did.

Two SQLite full-text indexes (FTS5, porter stemming, BM25 ranking) back the planner's search tools:
`flora.sqlite` (FLORA subtask sentences, built by `build_step_index.py` from the FLORA v2 step-table shards) and,
optionally, `argus.sqlite` (Argus arm-prefixed play-by-play steps, with the verbs that lead them in a `metadata`
row `verb_counts`). Both live in one directory (`--step-index-dir`); a missing index turns its search tool off.
"""

import contextlib
import json
import pathlib
import re
import sqlite3

STOP_WORDS = frozenset(
    ["a", "an", "the", "to", "of", "it", "its", "and", "or", "from", "with", "on", "in", "into", "at", "for"]
)
# Argus results carry ids offset from FLORA's, so a cited example_id names one step in either index.
ARGUS_ID_OFFSET = 1_000_000_000
MAX_RESULTS = 6
INDEXES = ("flora", "argus")

# The configured index directory, kept in a one-entry dict so `configure` can swap it without a global statement.
_configured: dict[str, pathlib.Path | None] = {"index_dir": None}


def configure(index_dir: pathlib.Path | None) -> None:
    _configured["index_dir"] = None if index_dir is None else pathlib.Path(index_dir).expanduser()


def index_dir() -> pathlib.Path | None:
    return _configured["index_dir"]


def installed() -> tuple[str, ...]:
    """The indexes present in the configured directory."""
    directory = index_dir()
    if directory is None:
        return ()
    return tuple(name for name in INDEXES if (directory / f"{name}.sqlite").is_file())


def _connect(index: str) -> sqlite3.Connection:
    if index not in installed():
        raise ValueError(f"No {index} step index is installed (looked for {index}.sqlite in {index_dir()}).")
    return sqlite3.connect(f"file:{index_dir() / f'{index}.sqlite'}?mode=ro", uri=True)


def search(query: str, index: str = "flora") -> list[dict]:
    """Up to six distinct training steps matching `query`, best first: all query words if any step has them all,
    else any of them. Each row is {id, text, dataset}."""
    terms = list(dict.fromkeys(t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOP_WORDS))
    if not terms:
        raise ValueError("Search with words describing an object or a motion.")
    offset = ARGUS_ID_OFFSET if index == "argus" else 0
    with contextlib.closing(_connect(index)) as db:
        for separator in (" AND ", " OR "):
            expression = separator.join(f'"{term}"' for term in terms)
            rows = db.execute(
                "SELECT rowid,text,dataset FROM docs WHERE docs MATCH ? AND kind='step' ORDER BY rank LIMIT 24",
                (expression,),
            ).fetchall()
            if rows:
                unique: dict[str, dict] = {}
                for row_id, text, dataset in rows:
                    unique.setdefault(text, {"id": row_id + offset, "text": text, "dataset": dataset})
                return list(unique.values())[:MAX_RESULTS]
    label = "Argus step" if index == "argus" else "FLORA instruction"
    raise ValueError(f"No {label} matched {query!r}. Search again using related keywords.")


def is_training_step(step: str, index: str = "argus") -> bool:
    """Whether `step` is, verbatim, a step of the index (a step copied from training always fits its style)."""
    if index not in installed():
        return False
    phrase = '"' + step.replace('"', '""') + '"'
    with contextlib.closing(_connect(index)) as db:
        try:
            rows = db.execute(
                "SELECT text FROM docs WHERE docs MATCH ? AND kind='step' LIMIT 200", (phrase,)
            ).fetchall()
        except sqlite3.OperationalError:
            return False
    return any(text == step for (text,) in rows)


def training_verb_counts(index: str = "argus") -> dict[str, int]:
    """How often each first word of an arm phrase leads a step of the index (empty without the index's verb table)."""
    if index not in installed():
        return {}
    with contextlib.closing(_connect(index)) as db:
        try:
            row = db.execute("SELECT value FROM metadata WHERE key='verb_counts'").fetchone()
        except sqlite3.OperationalError:
            return {}
    return json.loads(row[0]) if row else {}
