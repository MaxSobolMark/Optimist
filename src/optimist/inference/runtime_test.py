"""Exercise the native release loader and compare selection with the interactive protocol."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import huggingface_hub
import jax
import numpy as np
import pytest

from optimist.inference import OptimistRuntime
from optimist.policies import interactive_mot_policy as _interactive
from optimist.policies import mot_policy as _mot_policy
from optimist.policies import policy as _policy
from optimist.policies import policy_config as _policy_config
from scripts import convert_ltx25_backbone as _converter
from scripts.release import ltx_assets as _assets
from scripts.release import model_package as _package


class _Policy:
    can_generate_future = True
    can_compute_value = False
    policy_uses_generated_future = True
    metadata: ClassVar[dict] = {
        "expert_history_contract": {
            "segments": [{"kind": "action", "rows": ["history"], "echo_key": "history_echo", "is_pad_key": "is_pad"}]
        }
    }

    def __init__(self):
        self.round = 0
        self.decodes = []

    def reset(self):
        self.round = 0

    def check_prompt_path(self, observation):
        assert observation["prompt"] == "Now: lift. Next: carry."

    def prepare_observation(self, observation, *, timing=None):
        assert observation["history"] == [7]
        return _mot_policy.PreparedObservation({}, None, np.zeros((3, 1, 4, 4), np.float32))

    def generate_candidate_futures(self, prepared, count, *, diagnostic):
        assert not diagnostic
        self.round += 1
        return (np.arange(count, dtype=np.float32) + 10 * self.round).reshape(count, 1, 1, 1, 1)

    def sample_candidate_actions(self, prepared, latents):
        model = np.broadcast_to(latents[:, 0, 0], (len(latents), 90, 20))
        return [{"actions": row + 100} for row in model], model

    def decode_candidate_futures(self, prepared, latents):
        self.decodes.append(len(latents))
        return np.broadcast_to(np.asarray(latents, np.uint8), (len(latents), 2, 4, 4, 3))


class _Value:
    can_sample_actions = False
    can_compute_value = True
    policy_uses_generated_future = True
    metadata: ClassVar[dict] = {"expert_history_contract": {"segments": []}}

    def prepare_observation(self, observation):
        assert observation == {"prompt": "Now: lift."}

    def candidate_values(self, prepared, model_actions, latents):
        np.testing.assert_array_equal(model_actions[:, 0, 0], latents[:, 0, 0, 0, 0])
        return np.array([1, 4, 4, 3], np.float32)


@pytest.mark.parametrize(("model", "count"), [("Optimist-Base", 1), ("Optimist", 1), ("Optimist", 4)])
def test_load_and_predict_match_native_picker_and_reset(tmp_path, monkeypatch, model, count):
    policy = _Policy()
    devices = [SimpleNamespace(platform="gpu", id=i) for i in range(2)]
    loaded = []

    def restore(config, directory, *, mesh, **kwargs):
        assert Path(config.data.assets.assets_dir) == directory / "assets"
        assert Path(config.data.online_text_encoder.encoder_path) == tmp_path / "ltx25_text_encoder"
        loaded.append(directory)
        if directory == tmp_path / "policy/99999":
            assert mesh == [devices[0]]
            assert config.model.backbone.vae_include_decoder
            assert kwargs["enable_diagnostic_future_generation"]
            np.testing.assert_array_equal(jax.random.key_data(kwargs["rng"]), jax.random.key_data(jax.random.key(123)))
            return policy
        assert mesh == [devices[1]]
        return _Value()

    monkeypatch.setattr(_package, "verify_package", lambda path: _package.Manifest(model, {}))
    monkeypatch.setattr(jax, "local_devices", lambda: devices)
    monkeypatch.setattr(_policy, "make_mesh_on_devices", lambda selected: selected)
    monkeypatch.setattr(_policy_config, "create_trained_policy", restore)
    monkeypatch.setattr(_assets, "prepare_ltx", lambda cache, snapshot, **opts: cache)
    runtime = OptimistRuntime.from_pretrained(str(tmp_path), cache_dir=tmp_path, seed=123, num_candidates=count)
    assert loaded == [tmp_path / "policy/99999"] + ([tmp_path / "value/19999"] if count == 4 else [])
    assert runtime.metadata == policy.metadata

    request = {"prompt": "Now: lift. Next: carry.", "history": [7]}
    scorer = _interactive.ValuePolicyCandidateScorer(_Value(), frozenset({"history"})) if count == 4 else None
    server = _interactive.InteractiveMotPolicy(_Policy(), num_candidates=count, compute_candidate_values=scorer)
    reference = server.infer(
        {**request, "interactive_mode": "generate", "choose_best": True, "return_observation_frames": False}
    )
    result = runtime.predict(request)
    assert "future" not in result
    assert result["candidate_index"] == reference["chosen_index"] == (1 if count == 4 else 0)
    assert result["actions"].dtype == np.float32
    np.testing.assert_array_equal(result["actions"], reference["actions"])
    np.testing.assert_array_equal(result["scores"], reference["values"])
    np.testing.assert_array_equal(runtime.predict(request)["actions"], result["actions"] + 10)
    assert policy.decodes == []
    runtime.reset()
    recorded = runtime.predict(request, record_video=True)
    assert policy.decodes == [1]
    np.testing.assert_array_equal(recorded["actions"], result["actions"])
    np.testing.assert_array_equal(recorded["future"], reference["futures"][reference["chosen_index"]])


@pytest.mark.parametrize("fault", ["action", "model", "value", "shape"])
def test_invalid_candidates_never_produce_a_plan(fault):
    class Broken(_Policy):
        def sample_candidate_actions(self, prepared, latents):
            outputs, model = super().sample_candidate_actions(prepared, latents)
            if fault == "action":
                outputs[-1]["actions"][0, 0] = np.inf
            if fault == "model":
                model = model.copy()
                model[-1, 0, 0] = np.nan
            if fault == "shape":
                outputs = [{"actions": output["actions"][:, :14]} for output in outputs]
            return outputs, model

    def score(*args):
        return [2, 1, 0, np.nan if fault == "value" else 0]

    policy = Broken()
    with pytest.raises(ValueError, match=r"non-finite|absolute"):
        OptimistRuntime(policy, score).predict({"history": [7]}, record_video=True)
    assert not policy.decodes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_candidates": True},
        {"num_candidates": 2},
        {"seed": -1},
        {"seed": 2**32},
        {"local_files_only": True, "force_download": True},
    ],
)
def test_rejects_invalid_controls_before_loading(tmp_path, kwargs):
    with pytest.raises(ValueError, match=r"num_candidates|seed|local_files_only"):
        OptimistRuntime.from_pretrained(str(tmp_path), **kwargs)


def test_rejects_missing_manifest_unsupported_scorer_or_missing_gpu_before_ltx(tmp_path, monkeypatch):
    monkeypatch.setattr(_assets, "prepare_ltx", lambda *a, **kw: pytest.fail("unexpected LTX load"))
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        OptimistRuntime.from_pretrained(str(tmp_path))
    monkeypatch.setattr(_package, "verify_package", lambda path: _package.Manifest("Optimist-Base", {}))
    with pytest.raises(ValueError, match="no value scorer"):
        OptimistRuntime.from_pretrained(str(tmp_path), num_candidates=4)
    monkeypatch.setattr(jax, "local_devices", list)
    with pytest.raises(RuntimeError, match="GPU"):
        OptimistRuntime.from_pretrained(str(tmp_path))


def test_offline_mode_covers_model_snapshot_and_all_ltx_downloads(tmp_path, monkeypatch):
    commit = "b" * 40
    root = tmp_path / "snapshots" / commit
    root.mkdir(parents=True)
    payload = tmp_path / "cached"
    payload.write_bytes(b"{}")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    downloads = []

    def download(repo, *, filename, revision, **options):
        assert options == {"local_files_only": True, "token": False, "force_download": False}
        if repo == "example/model":
            assert (filename, revision) == ("manifest.json", "tag")
            return str(root / filename)
        assert revision == _converter._REVISION
        downloads.append(filename)
        return str(payload)

    def snapshot(repo, *, revision, allow_patterns, **options):
        assert revision == commit
        assert options == {"local_files_only": True, "token": False, "force_download": False}
        return str(root)

    def stop(*args):
        raise RuntimeError("reached projection")

    manifest = _package.Manifest("Optimist", {})
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(_package, "read_manifest", lambda path: manifest)
    monkeypatch.setattr(_package, "verify_package", lambda path: manifest)
    monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(_converter, "_VAE_FILES", {"vae/config.json": digest})
    monkeypatch.setattr(_assets, "_ENCODER_FILES", {"tokenizer/tokenizer.json": digest})
    monkeypatch.setattr(_assets, "_write_projection", stop)
    with pytest.raises(RuntimeError, match="reached projection"):
        OptimistRuntime.from_pretrained(
            "example/model", revision="tag", cache_dir=tmp_path, local_files_only=True, token=False
        )
    assert set(downloads) == {"vae/config.json", "tokenizer/tokenizer.json", _assets._CONNECTOR}
