"""ASPIRE-style skill lineages: task skills that improve from one episode to the next.

As in NVIDIA's ASPIRE, "training" is skill refinement: a skill is a short text recipe for one task that the agent reads
before acting. After each labelled episode, the same provider and model reflect on the episode's transcript and its
outcome and write the skill's next version, which the next episode reads.

A lineage is a chain of versions on disk, one directory per lineage under `home` (by default
`~/.local/share/planner_harness/skills`):

    <lineage>/lineage.json   name, task, harness family, creation time and, for a branch, the lineage and version it
                             started from
    <lineage>/vNNN.md        the skill text of version NNN (v000 is the starting point: empty, or the branch's source)
    <lineage>/vNNN.json      where version NNN came from: run, episode, outcome, harness, provider, model, change

Sessions continue a lineage from its newest version. Continuing from an earlier version starts a branch: a new lineage
whose v000 is that version's text, so no version is ever overwritten and any point can be picked up again later.

Lineages are kept apart by harness family: a skill written for ASPIRE with Optimist assumes Optimist chunks, which the
code kernel without Optimist (`aspire_code`, the Optimist harness with Optimist turned off) does not have, so each
family only lists and continues its own lineages.
"""

import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import tempfile

from apps.planner_harness import config as _config

SKILLS_HOME = (
    pathlib.Path(os.environ.get("PLANNER_HARNESS_HOME", "~/.local/share/planner_harness")).expanduser() / "skills"
)
# The providers whose CLI can answer a plain, tool-free reflection prompt.
LEARNING_PROVIDERS = ("claude_cli", "codex_cli")
# Character budgets of the episode digest the reflection reads.
DIGEST_CHARS = 60_000
_ARGUMENT_CHARS = 1_500
_RESULT_CHARS = 700
_REFLECTION_TIMEOUT_S = 600
_VERSION = re.compile(r"^v(\d{3,})\.md$")
FAMILY_NAMES = {"aspire_optimist": "ASPIRE with Optimist", "aspire_code": "ASPIRE code kernel without Optimist"}


def family(harness: str) -> str:
    """The lineage family of an ASPIRE harness: `aspire_optimist`, or `aspire_code` (its code kernel with Optimist
    turned off)."""
    if harness in FAMILY_NAMES:
        return harness
    raise ValueError(f"Skill lineages are for ASPIRE harnesses, not {harness!r}.")


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _write(path: pathlib.Path, text: str) -> None:
    """Write `text` to `path` through a rename, so readers (the console) never see a partial file."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as stream:
        stream.write(text)
    os.replace(stream.name, path)


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48].strip("-")
    return slug or "lineage"


# =============================================================================
# Lineages on disk


def versions(home: pathlib.Path, lineage: str) -> list[int]:
    directory = home / lineage
    if not (directory / "lineage.json").is_file():
        raise FileNotFoundError(f"No skill lineage {lineage!r} in {home}.")
    return sorted(int(match.group(1)) for path in directory.iterdir() if (match := _VERSION.match(path.name)))


def read_version(home: pathlib.Path, lineage: str, version: int) -> tuple[str, dict]:
    """The skill text and the provenance of one version."""
    stem = home / lineage / f"v{version:03d}"
    if not stem.with_suffix(".md").is_file():
        raise FileNotFoundError(f"Skill lineage {lineage!r} has no version {version}.")
    meta_path = stem.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return stem.with_suffix(".md").read_text(), meta


def create(
    home: pathlib.Path, name: str, task: str, *, harness: str, parent: dict | None = None, text: str = ""
) -> str:
    """A new lineage of `harness`'s family whose v000 holds `text`; `parent` ({"lineage", "version"}) marks a branch.
    Returns its id."""
    lineage_family = family(harness)
    name = name.strip()
    if not name:
        raise ValueError("Name the new skill lineage.")
    home.mkdir(parents=True, exist_ok=True)
    base = _slug(name)
    for suffix in range(1, 1000):
        lineage = base if suffix == 1 else f"{base}-{suffix}"
        try:
            (home / lineage).mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError(f"Too many skill lineages named {name!r}.")
    info = {"id": lineage, "name": name, "task": task, "harness": lineage_family, "created": _now(), "parent": parent}
    _write(home / lineage / "lineage.json", json.dumps(info, indent=2))
    _write(home / lineage / "v000.md", text)
    start = {"version": 0, "created": info["created"], "change": "branched" if parent else "empty starting skill"}
    _write(home / lineage / "v000.json", json.dumps({**start, **({"from": parent} if parent else {})}, indent=2))
    return lineage


def add_version(home: pathlib.Path, lineage: str, text: str, meta: dict) -> int:
    """Append `text` as the lineage's next version and return its number."""
    version = versions(home, lineage)[-1] + 1
    _write(
        home / lineage / f"v{version:03d}.json", json.dumps({"version": version, "created": _now(), **meta}, indent=2)
    )
    _write(home / lineage / f"v{version:03d}.md", text)
    return version


def lineage_family(home: pathlib.Path, lineage: str) -> str | None:
    """The family a lineage belongs to. Lineages made before families were recorded take it from their learned
    versions' harness; one with no learned version and no record belongs to neither."""
    info = json.loads((home / lineage / "lineage.json").read_text())
    if info.get("harness"):
        return info["harness"]
    for version in versions(home, lineage):
        meta_path = home / lineage / f"v{version:03d}.json"
        harness = json.loads(meta_path.read_text()).get("harness") if meta_path.is_file() else None
        if harness:
            return family(harness)
    return None


def check_family(home: pathlib.Path, lineage: str, harness: str) -> None:
    """Refuse to continue a lineage from the other harness family."""
    found, wanted = lineage_family(home, lineage), family(harness)
    if found is not None and found != wanted:
        raise ValueError(
            f"Skill lineage {lineage!r} belongs to {FAMILY_NAMES[found]}; a {FAMILY_NAMES[wanted]} session "
            "can only continue that family's lineages."
        )


def resolve(home: pathlib.Path, choice: dict, task: str, *, harness: str) -> tuple[str, int]:
    """The lineage and version a `harness` session starts from, for the console's learning choice:
    {"mode": "new", "name"}, or {"mode": "continue", "lineage", "version" (None: the newest)}. Continuing from an
    earlier version than the newest creates a branch in the same family."""
    mode = choice.get("mode")
    if mode == "new":
        return create(home, str(choice.get("name") or ""), task, harness=harness), 0
    if mode != "continue":
        raise ValueError(f"Unknown learning mode {mode!r}.")
    lineage = str(choice.get("lineage") or "")
    numbers = versions(home, lineage)
    check_family(home, lineage, harness)
    version = numbers[-1] if choice.get("version") is None else int(choice["version"])
    if version not in numbers:
        raise ValueError(f"Skill lineage {lineage!r} has no version {version}.")
    if version == numbers[-1]:
        return lineage, version
    text, _ = read_version(home, lineage, version)
    info = json.loads((home / lineage / "lineage.json").read_text())
    name = f"{info['name']} from v{version}"
    return create(home, name, task, harness=harness, parent={"lineage": lineage, "version": version}, text=text), 0


def catalog(home: pathlib.Path = SKILLS_HOME, harness: str | None = None) -> list[dict]:
    """Every lineage (only `harness`'s family, when given) with its family and its versions' provenance (no texts),
    newest activity first."""
    wanted = None if harness is None else family(harness)
    if not home.is_dir():
        return []
    lineages = []
    for directory in home.iterdir():
        info_path = directory / "lineage.json"
        if not info_path.is_file():
            continue
        info = json.loads(info_path.read_text())
        rows = []
        for version in versions(home, directory.name):
            meta_path = directory / f"v{version:03d}.json"
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {"version": version}
            rows.append({**meta, "version": version})
        lineage_harness = lineage_family(home, directory.name)
        if wanted is not None and lineage_harness != wanted:
            continue
        lineages.append({**info, "id": directory.name, "harness": lineage_harness, "versions": rows,
                         "updated": max((row.get("created") or "" for row in rows), default=info.get("created"))})  # fmt: skip
    return sorted(lineages, key=lambda lineage: lineage["updated"] or "", reverse=True)


def view(home: pathlib.Path, lineage: str, version: int) -> dict:
    """One version for the console: its text and provenance, the text it replaced (for branches' v000, the source
    version's), and the lineage it belongs to."""
    if not re.fullmatch(r"[a-z0-9-]+", lineage):
        raise ValueError(f"Invalid skill lineage {lineage!r}.")
    info = json.loads((home / lineage / "lineage.json").read_text())
    text, meta = read_version(home, lineage, version)
    previous = ""
    if version > 0:
        earlier = [number for number in versions(home, lineage) if number < version]
        previous = read_version(home, lineage, earlier[-1])[0] if earlier else ""
    elif info.get("parent"):
        parent = info["parent"]
        previous = read_version(home, parent["lineage"], int(parent["version"]))[0]
    return {"lineage": info, "version": version, "text": text, "meta": meta, "previous": previous}


# =============================================================================
# What the agent reads


def prompt_section(text: str, lineage: str, version: int) -> str:
    """The skill as the episode's agent reads it, after the rest of its instructions."""
    if not text.strip():
        return (
            "\n\n# Task skill\n\nThis task has no learned skill yet: this is the first recorded attempt of skill "
            f"lineage {lineage}. After this episode, what you did and how it turned out will be distilled into a "
            "skill for the next attempt, so work deliberately and say what you are trying and why."
        )
    return (
        f"\n\n# Task skill (lineage {lineage}, version {version})\n\nA recipe distilled from earlier attempts at this "
        "task, each labelled success or failure by the operator. Follow what it marks as verified, try what it "
        "suggests next, and re-ground every position in the current scene: objects move between attempts.\n\n"
        + text.strip()
    )


# =============================================================================
# Reflection after an episode


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f" [... {len(text) - limit} more characters]"


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif block.get("type") == "image":
            parts.append("[image]")
    return "\n".join(parts)


def _arguments_text(arguments) -> str:
    if isinstance(arguments, dict) and set(arguments) == {"code"}:
        return "\n" + _clip(str(arguments["code"]), _ARGUMENT_CHARS)
    return _clip(json.dumps(arguments), _ARGUMENT_CHARS)


def digest(transcript: pathlib.Path, episode: int, limit: int = DIGEST_CHARS) -> str:
    """One episode of a Codex or Claude transcript as plain text: the agent's messages, its tool calls with their
    arguments (code in full up to a budget) and the start of each result; images become [image]."""
    lines = []
    if transcript.is_file():
        for raw in transcript.read_text().splitlines():
            record = json.loads(raw)
            if record.get("episode") != episode:
                continue
            entry = record.get("entry") or {}
            item = entry.get("item") or {}
            if entry.get("type") == "item.completed" and item.get("type") == "agent_message":
                lines.append(f"AGENT: {item.get('text', '')}")
            elif entry.get("type") == "item.completed" and item.get("type") == "mcp_tool_call":
                lines.append(f"TOOL {item.get('tool')}: {_arguments_text(item.get('arguments'))}")
                result = item.get("error") or _result_text((item.get("result") or {}).get("content"))
                lines.append(f"RESULT: {_clip(str(result), _RESULT_CHARS)}")
            message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if entry.get("type") == "assistant" and block.get("type") == "text":
                    lines.append(f"AGENT: {block.get('text', '')}")
                elif entry.get("type") == "assistant" and block.get("type") == "tool_use":
                    name = str(block.get("name", "")).removeprefix("mcp__cap__")
                    lines.append(f"TOOL {name}: {_arguments_text(block.get('input'))}")
                elif block.get("type") == "tool_result":
                    lines.append(f"RESULT: {_clip(_result_text(block.get('content')), _RESULT_CHARS)}")
    text = "\n".join(lines)
    if len(text) <= limit:
        return text
    head = limit // 4
    tail = limit - head
    return (
        text[:head]
        + f"\n[... {len(text) - limit} characters from the middle of the episode omitted ...]\n"
        + text[-tail:]
    )


def reflection_prompt(task: str, harness: str, outcome: str, ended: str, skill: str, episode_digest: str) -> str:
    tools = (
        "observe, segment_object, supervised_action, move_to_pose and a python kernel driving Optimist "
        "(rig.imagine, rig.execute), the robot's learned world-action model"
        if harness == "aspire_optimist"
        else "observe, segment_object, supervised_action, move_to_pose and a python kernel that composes action "
        "chunks and runs them (rig.execute)"
    )
    return f"""You maintain a task skill for a robot agent on a bimanual rig: a short Markdown recipe that the \
next attempt at this task reads before it acts. As in NVIDIA's ASPIRE, learning happens by refining this text after \
every attempt.

Task: {task}
Tools in this attempt: {tools}.
Outcome, as labelled by the operator: {outcome}.
How the episode ended: {ended}.

The current skill (empty means this was the first attempt):
<skill>
{skill.strip()}
</skill>

What happened in this attempt (the agent's messages, tool calls and the start of each result):
<episode>
{episode_digest}
</episode>

Write the next version of the skill. Keep what this attempt supports, correct or drop what it contradicted, and add \
concrete lessons: approach and grasp strategies with the numbers that worked (heights, offsets, orientations, \
Now/Next texts, chunk lengths), failure modes with how to notice and recover from them, and how to check completion. \
Mark each point as verified (it worked in an attempt) or as a hypothesis to try next. Write instructions for the next \
attempt, not a story of this one. Objects move between attempts, so tie positions to perception, not fixed \
coordinates. Stay under 700 words.

Answer with exactly this layout: a first line `CHANGE: <one sentence saying what changed in the skill>`, a blank line, \
then the complete new skill in Markdown, with nothing after it."""


def reflection_command(provider: str, model: str, effort: str, output: pathlib.Path) -> list[str]:
    """The provider CLI call that answers the reflection prompt (read on stdin) without any tools."""
    if provider == "claude_cli":
        return [_config.claude_binary(), "-p", "--setting-sources", "", "--no-session-persistence", "--tools", "",
                "--output-format", "json", "--model", model, "--effort", effort]  # fmt: skip
    if provider == "codex_cli":
        return ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "--disable",
                "shell_tool", "-s", "read-only", "-m", model, "-c", f"model_reasoning_effort={effort}",
                "-o", str(output), "-"]  # fmt: skip
    raise ValueError(f"Skill learning needs a Claude or Codex planner, not {provider!r}.")


def parse_reflection(answer: str) -> tuple[str, str]:
    """(change, skill) from a reflection answer laid out as `CHANGE: ...`, a blank line, then the skill."""
    text = answer.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n|\n```$", "", text).strip()
    first, _, rest = text.partition("\n")
    if not first.upper().startswith("CHANGE:") or not rest.strip():
        raise ValueError(f"The reflection did not answer with a CHANGE line and a skill: {_clip(text, 300)!r}")
    return first.split(":", 1)[1].strip(), rest.strip() + "\n"


def reflect(provider: str, model: str, effort: str, prompt: str, env: dict[str, str]) -> tuple[str, str]:
    """Ask the provider for the next skill; returns (change, skill)."""
    with tempfile.TemporaryDirectory() as tmp:
        output = pathlib.Path(tmp) / "answer.txt"
        completed = subprocess.run(
            reflection_command(provider, model, effort, output),
            input=prompt,
            capture_output=True,
            text=True,
            cwd=tmp,
            env=env,
            timeout=_REFLECTION_TIMEOUT_S,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"Reflection failed ({completed.returncode}): {_clip(completed.stderr.strip(), 500)}")
        if provider == "claude_cli":
            reply = json.loads(completed.stdout)
            if reply.get("is_error"):
                raise RuntimeError(f"Reflection failed: {_clip(str(reply.get('result')), 500)}")
            answer = str(reply.get("result") or "")
        else:
            answer = output.read_text() if output.is_file() else ""
    return parse_reflection(answer)


class Learner:
    """One session's place in a lineage: the skill each episode reads, and the version each labelled episode adds."""

    def __init__(self, home: pathlib.Path, lineage: str, *, task: str, harness: str, provider: str, model: str,
                 effort: str) -> None:  # fmt: skip
        if provider not in LEARNING_PROVIDERS:
            raise ValueError(f"Skill learning needs a Claude or Codex planner, not {provider!r}.")
        self.home, self.lineage, self.task, self.harness = home, lineage, task, harness
        self.provider, self.model, self.effort = provider, model, effort

    @classmethod
    def start(cls, choice: dict, *, task: str, harness: str, provider: str, model: str, effort: str,
              home: pathlib.Path = SKILLS_HOME) -> "Learner":  # fmt: skip
        if provider not in LEARNING_PROVIDERS:
            raise ValueError(f"Skill learning needs a Claude or Codex planner, not {provider!r}.")
        lineage, _ = resolve(home, choice, task, harness=harness)
        return cls(home, lineage, task=task, harness=harness, provider=provider, model=model, effort=effort)

    def current(self) -> tuple[int, str]:
        version = versions(self.home, self.lineage)[-1]
        return version, read_version(self.home, self.lineage, version)[0]

    def prompt_section(self) -> str:
        version, text = self.current()
        return prompt_section(text, self.lineage, version)

    def learn(self, directory: pathlib.Path, episode: int, outcome: str, ended: str, env: dict[str, str]) -> dict:
        """Reflect on a finished episode and append the next version; returns its provenance."""
        version, text = self.current()
        prompt = reflection_prompt(
            self.task, self.harness, outcome, ended, text, digest(directory / "transcript.jsonl", episode)
        )
        change, skill = reflect(self.provider, self.model, self.effort, prompt, env)
        meta = {
            "run": directory.name,
            "episode": episode,
            "outcome": outcome,
            "ended": ended,
            "from_version": version,
            "harness": self.harness,
            "provider": self.provider,
            "model": self.model,
            "change": change,
        }
        new_version = add_version(self.home, self.lineage, skill, meta)
        return {"lineage": self.lineage, "version": new_version, **meta}
