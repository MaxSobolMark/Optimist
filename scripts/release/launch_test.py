"""Check Hub snapshot selection and the actual argument-to-serving-config path."""

from pathlib import Path
import sys
from types import SimpleNamespace

from huggingface_hub.errors import GatedRepoError
from huggingface_hub.errors import HfHubHTTPError
import pytest
import tyro

from optimist.training.config.configs import ltx as _ltx
from scripts import serve_policy as _serve
from scripts.release import launch as _launch
from scripts.release import ltx_assets as _assets
from scripts.release import model_package as _package


@pytest.mark.parametrize(
    "published", [(), ("README.md",), ("LICENSE", "NOTICE", "LTX-AUP.pdf", "README.md", "figure.png", "config.json")]
)
def test_freezes_the_resolved_revision_before_downloading(tmp_path, monkeypatch, published):
    commit = "4" * 40
    root = tmp_path / "snapshots" / commit
    root.mkdir(parents=True)
    (root / "manifest.json").symlink_to(tmp_path / "blobs" / "other")
    repo = "example/model"
    files = {"policy/99999/params/_METADATA": "a" * 64}

    def download(source, *, filename, revision):
        assert (source, filename, revision) == (repo, "manifest.json", "release")
        return str(root / filename)

    def snapshot(source, *, revision, allow_patterns):
        assert source == repo
        assert revision == commit
        assert set(allow_patterns) == {
            "manifest.json",
            *files,
            "LICENSE",
            "NOTICE",
            "LTX-AUP.pdf",
            "README.md",
            "figure.png",
            "config.json",
        }
        for name in published:
            if name in allow_patterns:
                (root / name).write_text(name)
        return str(root)

    monkeypatch.setattr(_launch.huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(_launch.huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(_package, "read_manifest", lambda path: _package.Manifest("Optimist-Base", files))
    assert _launch.resolve_package(repo, "release") == root
    assert {path.name for path in root.iterdir()} == {"manifest.json", *published}


def test_local_source_never_uses_the_hub(tmp_path, monkeypatch):
    monkeypatch.setattr(_launch.huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("unexpected download"))
    assert _launch.resolve_package(str(tmp_path), None) == tmp_path
    with pytest.raises(ValueError, match="revision"):
        _launch.resolve_package(str(tmp_path), "main")
    with pytest.raises(ValueError, match="existing"):
        _launch.resolve_package(str(tmp_path / "missing"), None)


@pytest.fixture
def launches(monkeypatch):
    from scripts.release import inkling as _inkling

    calls = []

    def standalone(executable, command, env):
        assert executable == sys.executable
        assert env["JAX_PLATFORMS"] == "cuda"
        calls.append((command, None))

    def cohost(command, *, cache_dir, port):
        calls.append((command, (cache_dir, port)))

    monkeypatch.setattr(_launch.os, "execve", standalone)
    monkeypatch.setattr(_inkling, "serve", cohost)
    return calls


@pytest.mark.parametrize(
    ("model", "options", "scored", "cohost"),
    [
        ("Optimist", [], False, True),
        ("Optimist", ["--policy-only"], False, False),
        ("Optimist", ["--best-of-n"], True, False),
        ("Optimist-Base", [], False, False),
    ],
)
def test_serving_uses_the_package_statistics_and_shared_ltx_assets(
    tmp_path, monkeypatch, launches, model, options, scored, cohost
):
    package = tmp_path / "model package"
    assets = tmp_path / "LTX"
    package.mkdir()
    port = 8123 if cohost else 8856
    argv = ["launch", str(package), "--cache-dir", "~/custom cache", "--port", str(port), *options]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(_package, "verify_package", lambda path: SimpleNamespace(model=model))
    monkeypatch.setattr(_assets, "prepare_ltx", lambda cache, snapshot: assets)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    _launch.cli()
    [(command, checker)] = launches
    assert checker == ((Path.home() / "custom cache", port) if cohost else None)
    assert command[:3] == [sys.executable, "-m", "scripts.serve_policy"]
    flags = command[3:]
    args = tyro.cli(_serve.Args, args=flags)
    _serve.validate_policy_arguments(args)
    assert args.host == "127.0.0.1"
    assert args.port == port
    assert args.interactive_candidates == (4 if scored else 1)
    ckpt = args.policy
    assert Path(ckpt.dir) == package / "policy/99999"
    config = _serve.load_checkpoint_config(ckpt, ckpt.config)
    assert Path(config.data.assets.assets_dir) == Path(ckpt.dir) / "assets"
    assert Path(config.model.expert_history.state.scaling_path) == Path(ckpt.dir) / "assets/expert_proprio_stats.json"
    assert Path(config.data.online_text_encoder.encoder_path) == assets / "ltx25_text_encoder"
    assert Path(config.data.online_text_encoder.projection_path) == assets / "text_projection.npz"
    assert Path(config.model.backbone.vae_params_path) == assets / "ltx25_backbone/vae_params"
    assert Path(config.model.backbone.uncond_text_embeddings_path) == package / "uncond_ltx_negative.npy"
    assert config.model.ici_data_parallelism == 1
    reference = (
        _ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME if model == "Optimist-Base" else _ltx.LTX25_OWN_MOTION_PDD_SERVE_NAME
    )
    twin = next(c for c in _ltx.CONFIGS if c.name == reference)
    assert config.policy_metadata == twin.policy_metadata
    if scored:
        assert Path(ckpt.value_dir) == package / "value/19999"
        value = _serve.load_checkpoint_config(ckpt, ckpt.value_config)
        assert Path(value.data.assets.assets_dir) == Path(ckpt.value_dir) / "assets"
        assert Path(value.model.backbone.vae_params_path) == assets / "ltx25_backbone/vae_params"
    else:
        assert ckpt.value_dir is None
        assert ckpt.value_config is None


@pytest.mark.parametrize(
    ("args", "expected", "model"),
    [
        ([], "CMU-AIRe/Optimist", "Optimist"),
        (["example/another-name"], "example/another-name", "Optimist"),
        (["CMU-AIRe/Optimist-Base"], "CMU-AIRe/Optimist-Base", "Optimist-Base"),
    ],
)
def test_launcher_resolves_default_and_explicit_hub_sources(tmp_path, monkeypatch, launches, args, expected, model):
    monkeypatch.chdir(tmp_path)
    # A directory named like the default repository must not shadow an implicit Hub download.
    (tmp_path / "CMU-AIRe/Optimist").mkdir(parents=True)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(sys, "argv", ["launch", *args])
    snapshot = tmp_path / ("a" * 40)
    manifest = SimpleNamespace(model=model, files={})
    monkeypatch.setattr(_package, "read_manifest", lambda path: manifest)
    monkeypatch.setattr(_package, "verify_package", lambda path: manifest)
    monkeypatch.setattr(_assets, "prepare_ltx", lambda cache, local: tmp_path)
    calls = []

    def download(source, *, filename, revision):
        calls.append((source, filename, revision))
        return str(snapshot / filename)

    monkeypatch.setattr(_launch.huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(_launch.huggingface_hub, "snapshot_download", lambda *a, **kw: str(snapshot))
    _launch.cli()
    assert calls == [(expected, "manifest.json", None)]
    [(command, checker)] = launches
    assert checker == ((Path.home() / ".cache/optimist", 8000) if manifest.model == "Optimist" else None)
    assert command[command.index("--interactive-candidates") + 1] == "1"
    assert "--policy.value-dir" not in command


def test_prepare_only_skips_checker_and_policy_servers(tmp_path, monkeypatch, launches):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(sys, "argv", ["launch", str(tmp_path), "--prepare-only", "--port", "8856"])
    monkeypatch.setattr(_package, "verify_package", lambda path: SimpleNamespace(model="Optimist"))
    prepared = []

    def prepare(cache, snapshot):
        prepared.append(cache)
        return tmp_path

    monkeypatch.setattr(_assets, "prepare_ltx", prepare)
    _launch.cli()
    assert prepared == [Path.home() / ".cache/optimist"]
    assert not launches


@pytest.mark.parametrize(
    ("options", "message"),
    [(["--port", "8856"], "Inkling 2 Mini uses port 8856"), (["--best-of-n", "--policy-only"], "--policy-only")],
)
def test_launcher_refuses_conflicting_modes_before_conversion(tmp_path, monkeypatch, capsys, options, message):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(sys, "argv", ["launch", str(tmp_path), *options])
    monkeypatch.setattr(_package, "verify_package", lambda path: SimpleNamespace(model="Optimist"))
    monkeypatch.setattr(_assets, "prepare_ltx", lambda *args: pytest.fail("unexpected LTX conversion"))
    with pytest.raises(SystemExit) as error:
        _launch.cli()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_base_rejects_scoring(tmp_path):
    with pytest.raises(ValueError, match="no value scorer"):
        _launch.package_layout("Optimist-Base", tmp_path, tmp_path, best_of_n=True)


@pytest.mark.parametrize(
    ("error_type", "status", "token", "hint"),
    [
        (HfHubHTTPError, 401, None, "hf auth login"),
        (GatedRepoError, 403, "example", "access terms"),
        (HfHubHTTPError, 403, "example", None),
    ],
)
def test_hub_access_hints_preserve_original_failures(monkeypatch, error_type, status, token, hint):
    error = error_type("Hub error")
    error.response = SimpleNamespace(status_code=status)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(sys, "argv", ["launch", "example/Optimist"])
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(_launch.huggingface_hub, "get_token", lambda: token)
    monkeypatch.setattr(_launch.huggingface_hub, "hf_hub_download", fail)
    with pytest.raises(error_type) as exc:
        _launch.cli()
    assert exc.value is error
    notes = getattr(error, "__notes__", [])
    if hint is None:
        assert not notes
    else:
        assert any(hint in note for note in notes)
