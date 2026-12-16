import json
import pathlib

import pytest

from apps.planner_harness import aspire_skills as skills


def _transcript(path: pathlib.Path, entries: list[tuple[int, dict]]) -> None:
    path.write_text("".join(json.dumps({"wall_s": 0.0, "episode": episode, "entry": entry}) + "\n"
                            for episode, entry in entries))  # fmt: skip


def test_a_lineage_grows_one_version_per_episode_and_an_earlier_version_starts_a_branch(tmp_path: pathlib.Path):
    lineage, version = skills.resolve(
        tmp_path, {"mode": "new", "name": "Bottle opening"}, "Open the bottle.", harness="aspire_optimist"
    )
    assert (lineage, version) == ("bottle-opening", 0)
    assert skills.read_version(tmp_path, lineage, 0)[0] == ""
    assert skills.add_version(tmp_path, lineage, "Grip low.\n", {"outcome": "failure"}) == 1
    assert skills.add_version(tmp_path, lineage, "Grip low.\nTwist left.\n", {"outcome": "success"}) == 2

    assert skills.resolve(
        tmp_path, {"mode": "continue", "lineage": lineage, "version": None}, "Open.", harness="aspire_optimist"
    ) == (lineage, 2)
    assert skills.resolve(
        tmp_path, {"mode": "continue", "lineage": lineage, "version": 2}, "Open.", harness="aspire_optimist"
    ) == (lineage, 2)
    branch, start = skills.resolve(
        tmp_path, {"mode": "continue", "lineage": lineage, "version": 1}, "Open.", harness="aspire_optimist"
    )

    assert (branch, start) == ("bottle-opening-from-v1", 0)
    assert skills.read_version(tmp_path, branch, 0)[0] == "Grip low.\n"
    assert skills.versions(tmp_path, lineage) == [0, 1, 2]
    view = skills.view(tmp_path, branch, 0)
    assert view["lineage"]["parent"] == {"lineage": lineage, "version": 1}
    assert view["previous"] == "Grip low.\n"
    assert skills.view(tmp_path, lineage, 2)["previous"] == "Grip low.\n"
    catalog = {entry["id"]: entry for entry in skills.catalog(tmp_path)}
    assert [row["outcome"] for row in catalog[lineage]["versions"][1:]] == ["failure", "success"]
    assert catalog[branch]["parent"]["version"] == 1
    with pytest.raises(ValueError, match="Invalid"):
        skills.view(tmp_path, "../etc", 0)
    with pytest.raises(ValueError, match="no version 7"):
        skills.resolve(
            tmp_path, {"mode": "continue", "lineage": lineage, "version": 7}, "Open.", harness="aspire_optimist"
        )


def test_lineages_are_kept_apart_by_harness_family(tmp_path: pathlib.Path):
    optimist = skills.create(tmp_path, "lid", "Close the lid.", harness="aspire_optimist")
    code = skills.create(tmp_path, "lid", "Close the lid.", harness="aspire_code")
    # A lineage made before families were recorded takes its family from its learned versions.
    legacy = skills.create(tmp_path, "old", "Close the lid.", harness="aspire_code")
    info_path = tmp_path / legacy / "lineage.json"
    info_path.write_text(json.dumps({key: value for key, value in json.loads(info_path.read_text()).items()
                                     if key != "harness"}))  # fmt: skip
    skills.add_version(tmp_path, legacy, "Press the corners.\n", {"outcome": "success", "harness": "aspire_optimist"})

    assert {entry["id"] for entry in skills.catalog(tmp_path, "aspire_optimist")} == {optimist, legacy}
    assert [entry["id"] for entry in skills.catalog(tmp_path, "aspire_code")] == [code]
    assert len(skills.catalog(tmp_path)) == 3
    branch, _ = skills.resolve(tmp_path, {"mode": "continue", "lineage": legacy, "version": 0}, "Close.",
                               harness="aspire_optimist")  # fmt: skip
    assert skills.lineage_family(tmp_path, branch) == "aspire_optimist"
    with pytest.raises(ValueError, match="belongs to ASPIRE with Optimist"):
        skills.resolve(tmp_path, {"mode": "continue", "lineage": optimist, "version": None}, "Close.",
                       harness="aspire_code")  # fmt: skip
    with pytest.raises(ValueError, match="not 'planner'"):
        skills.create(tmp_path, "x", "Close.", harness="planner")


def test_the_digest_reads_one_episode_of_codex_or_claude_without_images(tmp_path: pathlib.Path):
    path = tmp_path / "transcript.jsonl"
    codex_call = {"type": "mcp_tool_call", "tool": "python", "arguments": {"code": "rig.imagine('Pick.')"},
                  "result": {"content": [{"type": "text", "text": "ok"}, {"type": "image", "data": "AAAA"}]}}  # fmt: skip
    _transcript(path, [
        (1, {"type": "item.completed", "item": {"type": "agent_message", "text": "Episode one."}}),
        (2, {"type": "item.completed", "item": {"type": "agent_message", "text": "Grasp the cap."}}),
        (2, {"type": "item.started", "item": codex_call}),
        (2, {"type": "item.completed", "item": codex_call}),
        (2, {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "Then twist."},
            {"type": "tool_use", "name": "mcp__cap__move_to_pose", "input": {"arm": "right"}}]}}),
        (2, {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x" * 5000}]}}),
    ])  # fmt: skip

    text = skills.digest(path, 2)

    assert "Episode one." not in text
    assert text.count("TOOL python") == 1
    assert "rig.imagine('Pick.')" in text
    assert "[image]" in text
    assert "AAAA" not in text
    assert 'TOOL move_to_pose: {"arm": "right"}' in text
    assert "AGENT: Then twist." in text
    assert "more characters" in text
    assert len(skills.digest(path, 2, limit=200)) < 400


def test_a_reflection_answer_needs_a_change_line_and_a_skill():
    assert skills.parse_reflection("CHANGE: Twist left.\n\n# Skill\nTwist left.") == (
        "Twist left.",
        "# Skill\nTwist left.\n",
    )
    assert skills.parse_reflection("```markdown\nCHANGE: a\n\nb\n```") == ("a", "b\n")
    with pytest.raises(ValueError, match="CHANGE"):
        skills.parse_reflection("Here is the skill: twist left.")


def test_learning_appends_the_reflected_skill_with_its_episode(tmp_path: pathlib.Path, monkeypatch):
    home = tmp_path / "skills"
    learner = skills.Learner.start({"mode": "new", "name": "pack"}, task="Pack.", harness="aspire_optimist",
                                   provider="codex_cli", model="gpt", effort="high", home=home)  # fmt: skip
    assert "no learned skill yet" in learner.prompt_section()
    run = tmp_path / "20261210T000000Z-abc"
    run.mkdir()
    _transcript(
        run / "transcript.jsonl", [(1, {"type": "item.completed", "item": {"type": "agent_message", "text": "Lift."}})]
    )
    prompts = []

    def fake_reflect(provider, model, effort, prompt, env):
        prompts.append(prompt)
        return "Lift first.", "Lift the bin 5 cm first (verified).\n"

    monkeypatch.setattr(skills, "reflect", fake_reflect)
    update = learner.learn(run, 1, "success", "the agent finished", {})

    assert update["version"] == 1
    assert update["run"] == run.name
    assert update["outcome"] == "success"
    assert "AGENT: Lift." in prompts[0]
    assert "Outcome, as labelled by the operator: success." in prompts[0]
    assert "Lift the bin 5 cm first" in learner.prompt_section()
    assert "version 1" in learner.prompt_section()
    with pytest.raises(ValueError, match="Claude or Codex"):
        skills.Learner.start({"mode": "new", "name": "x"}, task="Pack.", harness="aspire_optimist", provider="agy_cli",
                             model="g", effort="low", home=home)  # fmt: skip


def test_the_reflection_reads_its_prompt_on_stdin_without_tools(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setattr(skills._config, "claude_binary", lambda: "claude")
    codex = skills.reflection_command("codex_cli", "gpt", "high", tmp_path / "answer.txt")
    claude = skills.reflection_command("claude_cli", "opus", "low", tmp_path / "answer.txt")
    assert codex[-1] == "-"
    assert codex[codex.index("-o") + 1] == str(tmp_path / "answer.txt")
    assert not any("mcp_servers" in part for part in codex)
    assert claude[claude.index("--tools") + 1] == ""
    assert "--" not in claude
