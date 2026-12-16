import json
import pathlib
import sys
import types

import cv2
import numpy as np
import pytest

from apps.planner_harness.planner import providers

MODELS_JSON = pathlib.Path(__file__).parents[1] / "models.json"


@pytest.fixture(autouse=True)
def _empty_catalog():
    yield
    providers.set_catalog({})


def _write_catalog(tmp_path: pathlib.Path, spec: dict) -> pathlib.Path:
    path = tmp_path / "models.json"
    path.write_text(json.dumps(spec))
    return path


def test_the_shipped_catalog_loads_with_its_defaults():
    catalog = providers.load_catalog(MODELS_JSON)
    assert "scripted" in catalog
    assert not any(name.startswith("_") for name in catalog)
    for role, name in providers.defaults().items():
        assert name in catalog, f"default {role} {name!r} is not a catalog entry"


def test_an_entry_sets_label_model_efforts_and_max_images(tmp_path: pathlib.Path):
    entry = {"kind": "scripted", "model": "m-1", "label": "My model", "efforts": ["low", "high"], "max_images": 3}
    catalog = providers.load_catalog(_write_catalog(tmp_path, {"models": {"mine": entry}}))
    assert catalog["mine"].describe() == {
        "name": "mine",
        "label": "My model",
        "model": "m-1",
        "efforts": ["low", "high"],
    }
    assert catalog["mine"].max_images == 3


def test_a_local_catalog_beside_the_catalog_adds_models_and_defaults(tmp_path: pathlib.Path):
    path = _write_catalog(tmp_path, {"models": {"shared": {"kind": "scripted"}}, "defaults": {"planner": "shared"}})
    providers.local_catalog_path(path).write_text(
        json.dumps({"models": {"ours": {"kind": "scripted"}}, "defaults": {"checker": "ours"}})
    )
    assert set(providers.load_catalog(path)) == {"shared", "ours"}
    assert providers.defaults() == {"planner": "shared", "checker": "ours"}


def test_an_unknown_kind_is_refused(tmp_path: pathlib.Path):
    with pytest.raises(ValueError, match="unknown kind"):
        providers.load_catalog(_write_catalog(tmp_path, {"models": {"x": {"kind": "nope"}}}))


def test_python_factory_and_registered_module_kinds(tmp_path: pathlib.Path, monkeypatch):
    module = types.ModuleType("planner_harness_test_provider")

    @providers.register("echo_test")
    class Echo(providers.Provider):
        def ask(self, prompt, schema, images, *, effort, role, artifacts):
            return {"answer": self.options["reply"]}

    module.make = Echo
    monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = {
        "provider_modules": [module.__name__],
        "models": {
            "by_factory": {"kind": "python", "factory": f"{module.__name__}:make", "reply": "yes"},
            "by_kind": {"kind": "echo_test", "reply": "no"},
        },
    }
    providers.load_catalog(_write_catalog(tmp_path, spec))
    assert providers.yes_no("by_factory", "Layout.", b"\xff\xd8", "Is it?")["answer"] == "yes"
    assert providers.yes_no("by_kind", "Layout.", b"\xff\xd8", "Is it?")["answer"] == "no"


def test_a_factory_must_return_a_provider(tmp_path: pathlib.Path, monkeypatch):
    module = types.ModuleType("planner_harness_test_bad_factory")
    module.make = lambda name, **fields: object()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = {"models": {"bad": {"kind": "python", "factory": f"{module.__name__}:make"}}}
    with pytest.raises(TypeError, match="must return a Provider"):
        providers.load_catalog(_write_catalog(tmp_path, spec))


def test_scripted_checker_answers_no_then_yes_and_never_fails():
    providers.set_catalog({"scripted": providers.Scripted("scripted", until_after=2)})
    answers = [providers.yes_no("scripted", "Layout.", b"\xff\xd8", "Is the towel folded?")["answer"] for _ in range(4)]
    assert answers == ["no", "yes", "no", "yes"]
    assert providers.yes_no("scripted", "Layout.", b"\xff\xd8", "Has the towel fallen off?")["answer"] == "no"


def test_an_openai_compatible_entry_downscales_images_beyond_its_max_image_side(tmp_path: pathlib.Path, monkeypatch):
    sent = []

    def call(url, method, body, headers, timeout):
        sent.append(body)
        return {"choices": [{"message": {"content": '{"answer": "yes"}'}}]}

    monkeypatch.setattr(providers._HttpJson, "call", staticmethod(call))
    entry = {"kind": "openai_compatible", "base_urls": ["http://127.0.0.1:1"], "max_image_side": 960}
    model = providers.load_catalog(_write_catalog(tmp_path, {"models": {"vlm": entry}}))["vlm"]
    images = []
    for name, (height, width) in {"wide.jpg": (1068, 1424), "small.jpg": (480, 640)}.items():
        ok, encoded = cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))
        assert ok
        (tmp_path / name).write_bytes(encoded.tobytes())
        images.append(tmp_path / name)
    reply = model.ask("Is it done?", {"type": "object"}, images, effort="low", role="checker", artifacts=tmp_path)

    assert reply == {"answer": "yes"}
    urls = [part["image_url"]["url"] for part in sent[0]["messages"][0]["content"] if part["type"] == "image_url"]
    shapes = [
        cv2.imdecode(np.frombuffer(providers.decode_data_url(url), np.uint8), cv2.IMREAD_COLOR).shape for url in urls
    ]
    assert shapes == [(720, 960, 3), (480, 640, 3)]
