import base64
import json
import pathlib
import tempfile
import threading

import numpy as np
import pytest

from apps.planner_harness import broker
from apps.planner_harness import config as _config
from apps.planner_harness import launcher
from apps.planner_harness.planner import agent
from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import search
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.planner import task_graph
from apps.planner_harness.planner import task_graph_test
from apps.planner_harness.rig_client import link


@pytest.fixture
def trial(tmp_path: pathlib.Path, monkeypatch):
    """A broker serving one trial with the scripted planner and checker, reachable the way the rig client reaches it."""
    providers.set_catalog(
        {"scripted": providers.Scripted("scripted"), "other": providers.Scripted("other", efforts=["low", "high"])}
    )
    _settings.replace(_settings.Settings(planner="scripted", checker="scripted"))
    guide.configure("test robot", "The rig client supplies three RGB views.")
    search.configure(None)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state = broker.TrialState(run_dir, task_graph.GraphStore(tmp_path / "graphs"))
    # The pytest node name and xdist worker suffix can exceed the Unix socket path limit.
    with tempfile.TemporaryDirectory() as directory:
        socket_path = str(pathlib.Path(directory) / "planner.sock")
        with broker.BrokerServer(socket_path, state) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            monkeypatch.setenv("HARNESS_SOCKET", socket_path)
            try:
                yield state
            finally:
                server.shutdown()
    providers.set_catalog({})
    _settings.replace(_settings.Settings())


def _jpeg_b64() -> str:
    return base64.b64encode(link.jpeg(np.full((48, 64, 3), 90, np.uint8))).decode()


def test_settings_take_legacy_names_and_record_rig_settings(trial: broker.TrialState):
    reply = link.forward_settings({"model": "other", "effort": "high", "failcheck": "off", "n": "3", "server": "pdd"})
    assert reply["errors"] == []
    current = _settings.current()
    assert (current.planner, current.planner_effort, current.fail_check) == ("other", "high", False)
    assert trial.rebuild
    info = json.loads((trial.run_dir / "run.json").read_text())
    assert info["planner"] == "other"
    assert info["rig_n"] == "3"
    assert info["rig_server"] == "pdd"


def test_new_planner_instructions_give_the_planner_a_fresh_transcript_on_them(trial: broker.TrialState):
    reply = link.forward_settings({"instructions": "Prefer a hand-over.\nKeep reaches short."})
    assert reply["errors"] == []
    assert _settings.current().instructions == "Prefer a hand-over.\nKeep reaches short."
    assert trial.rebuild
    assert (
        json.loads((trial.run_dir / "run.json").read_text())["instructions"]
        == "Prefer a hand-over.\nKeep reaches short."
    )


def test_a_refused_setting_changes_nothing(trial: broker.TrialState):
    reply = link.forward_settings({"planner": "missing", "until": "off"})
    assert reply["errors"]
    assert _settings.current().planner == "scripted"
    assert _settings.current().until


def _frame(height: int, width: int, value: int) -> np.ndarray:
    return np.full((height, width, 3), value, np.uint8)


# Cameras of different sizes and colours, so a wrong tile or a wrong camera is visible.
_CAMERAS = {"top": _frame(48, 64, 40), "left_wrist": _frame(60, 80, 120), "right_wrist": _frame(30, 40, 200)}


def _decision(trial: broker.TrialState) -> dict:
    """The scripted planner's first decision: a PolicyUntil whose checker sees the left wrist camera."""
    observation = json.dumps({"executed_seconds": 0.0, "arms": []})
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    return link.decide({"episode": "e1", "task": "Fold the towel.", "observation": observation, "images": images})


def _record_checks(monkeypatch) -> list[dict]:
    asked = []
    monkeypatch.setattr(providers, "yes_no", lambda name, layout, image, question: asked.append(
        {"layout": layout, "image": image, "question": question}) or {"answer": "no", "model": name})  # fmt: skip
    return asked


def test_a_decision_and_a_check_round_trip(trial: broker.TrialState):
    reply = _decision(trial)
    assert reply["prompt"].startswith("Now: Grasp the near edge")
    assert (reply["view"], bool(reply["until"]), bool(reply["fail_if"])) == ("left_wrist", True, True)
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    verdict = link.decide(
        {"kind": "verify", "question": reply["until"], "role": "until", "images": images, "view": reply["view"]}
    )
    assert verdict["answer"] in ("yes", "no")
    events = [json.loads(line) for line in (trial.run_dir / "events.jsonl").read_text().splitlines()]
    assert "observation" in [event["event"] for event in events]
    assert [event["view"] for event in events if event["event"] == "until_verdict"] == ["left_wrist"]


@pytest.mark.parametrize(("rig_file", "answer"), [("yam_example.json", "yes"), ("xarm_example.json", "no")])
def test_default_checker_sends_both_wrist_views_to_local_inkling(
    trial: broker.TrialState, monkeypatch: pytest.MonkeyPatch, rig_file: str, answer: str
):
    # Isolate the shipped catalog from any operator's models.local.json.
    catalog = trial.run_dir / "models.json"
    catalog.write_bytes(pathlib.Path(__file__).with_name("models.json").read_bytes())
    monkeypatch.setattr(providers, "_defaults", {})
    providers.load_catalog(catalog)
    rig_path = pathlib.Path(__file__).with_name("rigs") / rig_file
    rig = _config.load_rig(rig_path)
    args = launcher.build_parser().parse_args(["live", "--rig", str(rig_path), "--planner", "scripted"])
    settings = launcher.initial_settings(args, rig)
    assert isinstance(providers.get(settings.checker), providers.OpenAICompatible)
    assert all(level.checker == settings.checker for level in rig.levels)
    _settings.replace(settings)
    question = "Are both hands holding the towel?"
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    calls = []

    def call(url, method, body, headers, timeout):
        calls.append((method, url))
        if method == "GET":
            return {"data": [{"id": "inkling-2-mini"}]}
        assert body["model"] == "inkling-2-mini"
        assert body["response_format"]["json_schema"]["schema"] == providers.YES_NO_SCHEMA
        content = body["messages"][0]["content"]
        assert question in content[0]["text"]
        urls = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
        assert urls == [f"data:image/jpeg;base64,{images[view]}" for view in ("left_wrist", "right_wrist")]
        return {"choices": [{"message": {"content": json.dumps({"answer": answer})}}]}

    monkeypatch.setattr(providers._HttpJson, "call", staticmethod(call))
    launcher.setup_models(settings, rig)
    verdict = link.decide({"kind": "verify", "question": question, "images": images, "view": "both_wrists"})
    assert verdict == {"answer": answer, "model": "inkling-2-mini", "view": "both_wrists"}
    assert calls == [
        ("GET", "http://127.0.0.1:8856/v1/models"),
        ("POST", "http://127.0.0.1:8856/v1/chat/completions"),
    ]


def test_the_checker_sees_only_the_camera_the_planner_chose(trial: broker.TrialState, monkeypatch):
    asked = _record_checks(monkeypatch)
    reply = _decision(trial)
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    link.decide({"kind": "verify", "question": reply["until"], "role": "until", "images": images, "view": "top"})
    assert list(asked[0]["image"]) == ["top"]
    assert asked[0]["image"]["top"] == base64.b64decode(images["top"])
    assert asked[0]["layout"] == guide.rig().camera_descriptions["top"]
    # ShowChecks still gets all three views.
    assert trial.loop_checks[0]["images"] == images
    assert trial.loop_checks[0]["view"] == "top"


def test_a_rigs_camera_description_is_what_the_checker_reads_about_its_view(trial: broker.TrialState, monkeypatch):
    descriptions = {**guide.rig().camera_descriptions, "top": "A camera faces the robot across its table."}
    monkeypatch.setattr(guide, "_configured", {"rig": guide.RigText("test robot", "Three views.", descriptions)})
    asked = _record_checks(monkeypatch)
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    link.decide({"kind": "verify", "question": "Is it folded?", "role": "until", "images": images, "view": "top"})
    assert asked[0]["layout"] == "A camera faces the robot across its table."


def test_the_planner_must_name_a_camera_for_the_checker():
    tools = agent.Tools()
    arguments = {"now": "Fold the towel in half with both hands.", "next": "", "example_id": 0,
                 "view": "side", "until": "Is the towel folded?", "fail_if": "Is the towel on the floor?"}  # fmt: skip
    with pytest.raises(ValueError, match="one of top, left_wrist, right_wrist"):
        tools.execute("PolicyUntil", arguments)
    tools.execute("PolicyUntil", {**arguments, "view": "top"})
    assert tools.output["view"] == "top"


def test_an_unknown_request_kind_comes_back_as_an_error(trial: broker.TrialState):
    with pytest.raises(RuntimeError, match="Unknown request kind"):
        link.decide({"kind": "nonsense"})


def _jpeg_of(height: int, width: int) -> str:
    return base64.b64encode(agent.jpeg(np.full((height, width, 3), 90, np.uint8))).decode()


def test_the_checker_gets_each_camera_as_its_own_picture(trial: broker.TrialState, monkeypatch):
    asked = {}
    monkeypatch.setattr(providers, "yes_no", lambda name, layout, image, question: asked.update(
        layout=layout, image=image) or {"answer": "no", "model": name})  # fmt: skip
    images = {"top": _jpeg_of(300, 500), "left_wrist": _jpeg_of(350, 460), "right_wrist": _jpeg_of(340, 450)}
    link.decide(
        {"kind": "verify", "question": "Is it folded?", "role": "until", "images": images, "state": "Three cameras."}
    )
    assert asked["layout"] == "Three cameras."
    assert list(asked["image"]) == ["top", "left_wrist", "right_wrist"]
    assert asked["image"]["top"] == base64.b64decode(images["top"])
    assert len(trial.loop_checks) == 1
    assert trial.loop_checks[0]["images"] == images

    # A checker that takes fewer pictures gets them side by side, unscaled.
    monkeypatch.setattr(providers.get("scripted"), "max_images", 2)
    link.decide(
        {"kind": "verify", "question": "Is it folded?", "role": "until", "images": images, "state": "Three cameras."}
    )
    composite = agent._decode(asked["image"])
    assert composite.shape == (350, 500 + 460 + 450 + 2 * 4, 3)
    assert "side by side: the top camera, then the left wrist camera, then the right wrist camera" in asked["layout"]


def test_show_checks_keeps_every_view_at_full_resolution():
    narrow = {"top": _jpeg_of(300, 500), "left_wrist": _jpeg_of(350, 460), "right_wrist": _jpeg_of(340, 450)}
    wide = {role: _jpeg_of(720, 1280) for role in ("top", "left_wrist", "right_wrist")}
    checks = [
        {"images": narrow, "question": "Is the sleeve folded?", "role": "until"},
        {"images": narrow, "question": "Did the shirt fall?", "role": "failure"},
        {"images": wide, "question": "Is the shirt folded?", "role": "until"},
    ]
    pictures, chunks = agent.checks_pictures(checks)
    assert chunks == 2
    shapes = {name: picture.shape for name, picture in pictures.items()}
    # The until and failure checks after chunk 1 share one row; chunk 2's row would be too wide, so it is split.
    assert shapes == {
        "checker views after chunk 1": (350 + agent.LABEL_HEIGHT, 500 + 460 + 450 + 2 * 4, 3),
        "checker top view after chunk 2": (720 + agent.LABEL_HEIGHT, 1280, 3),
        "checker left wrist view after chunk 2": (720 + agent.LABEL_HEIGHT, 1280, 3),
        "checker right wrist view after chunk 2": (720 + agent.LABEL_HEIGHT, 1280, 3),
    }


def test_the_planner_sends_the_rigs_jpeg_bytes_without_compressing_them_again():
    data = agent.jpeg(np.full((48, 64, 3), 90, np.uint8))
    assert base64.b64decode(agent._jpeg_url(data).split(",", 1)[1]) == data


def _graph_decision(observation: dict, episode: str = "g1") -> dict:
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    return link.decide({"episode": episode, "task": task_graph_test.TASK, "observation": json.dumps(observation),
                        "images": images})  # fmt: skip


def _graph_trial(trial: broker.TrialState, **step_changes) -> task_graph.TaskGraph:
    raw = task_graph_test.graph_json()
    raw["steps"][0].update(step_changes)
    graph = task_graph.parse_graph(raw)
    assert trial.graphs is not None
    trial.graphs.put(graph)
    _settings.replace(_settings.Settings(planner="scripted", checker="scripted", graph=True))
    return graph


def test_a_graph_trial_runs_its_steps_without_the_planner(trial: broker.TrialState, monkeypatch):
    graph = _graph_trial(trial, view=task_graph.BOTH_WRISTS, until="Are both grippers closed on the white marker?")
    monkeypatch.setattr(agent, "decide", lambda *args, **kwargs: pytest.fail("the planner was asked"))
    reply = _graph_decision({"executed_seconds": 0.0})
    assert reply["prompt"] == task_graph.step_reply(graph.step("grasp"), now_only=False)["prompt"]
    assert (reply["view"], reply["graph_step"]) == (task_graph.BOTH_WRISTS, "grasp")

    asked = _record_checks(monkeypatch)
    images = {role: base64.b64encode(link.jpeg(frame)).decode() for role, frame in _CAMERAS.items()}
    link.decide(
        {"kind": "verify", "question": reply["until"], "role": "until", "images": images, "view": reply["view"]}
    )
    assert list(asked[0]["image"]) == ["left_wrist", "right_wrist"]
    assert asked[0]["layout"] == guide.rig().camera_descriptions[task_graph.BOTH_WRISTS]

    assert _graph_decision({"previous_until_result": {"reason": "yes"}})["graph_step"] == "place"
    assert _graph_decision({"previous_until_result": {"reason": "yes"}}) == {"done": True}
    events = [json.loads(line) for line in (trial.run_dir / "events.jsonl").read_text().splitlines()]
    assert [e["graph_step"] for e in events if e["event"] == "tool_call"] == ["grasp", "place"]
    # A new episode starts the graph again.
    assert _graph_decision({}, episode="g2")["graph_step"] == "grasp"


class _Resumer(providers.Scripted):
    def chat(self, messages, schema, *, effort, role, artifacts):
        assert "ResumeGraph" in schema["properties"]["name"]["enum"]
        assert "handed you the decision" in messages[-1]["content"][0]["text"]
        return {"name": "ResumeGraph", "arguments": {"step": "place"}}


def test_a_step_can_hand_the_planner_a_decision_until_it_resumes_the_graph(trial: broker.TrialState):
    providers.set_catalog({"scripted": _Resumer("scripted")})
    _graph_trial(trial, on_limit=task_graph.PLANNER)
    _graph_decision({})
    reply = _graph_decision({"previous_until_result": {"reason": "chunk cap reached"}})
    assert reply["graph_step"] == "place"
    assert not trial.graph_handoff


def test_a_graph_trial_refuses_a_task_without_a_graph(trial: broker.TrialState):
    _settings.replace(_settings.Settings(planner="scripted", checker="scripted", graph=True))
    with pytest.raises(RuntimeError, match="No task graph for"):
        _graph_decision({})
