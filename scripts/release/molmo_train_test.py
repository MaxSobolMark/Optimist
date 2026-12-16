import os
from pathlib import Path
import subprocess
from unittest import mock

import pytest

from scripts.release import molmo_train


@pytest.mark.parametrize("expert", ["action", "value"])
@mock.patch.dict(os.environ)
def test_preparation_and_restart_share_outputs(monkeypatch, tmp_path: Path, expert: str):
    monkeypatch.setenv("OPTIMIST_MOLMO_ROOT", str(tmp_path))
    monkeypatch.setenv("OPTIMIST_MOLMO_RUN", "gs://example/isolated/")
    os.environ.pop("OPTIMIST_MOLMO_DATA", None)
    monkeypatch.setenv("OPTIMIST_MOLMO_MODEL", "gs://example/weights")
    commands = {}

    def execute(module, *args):
        assert os.environ["OPTIMIST_MOLMO_DATA"] == "gs://example/isolated/molmo_yam"
        commands.setdefault(module, []).append(args)
        if module == "compute_norm_stats":
            joint = Path(args[args.index("--output-dir") + 1]) / "joint"
            joint.mkdir(parents=True)
            (joint / "norm_stats.json").touch()
        if module == "build_rolling_fragment_catalog":
            plan = Path(args[args.index("--output-dir") + 1])
            (plan / "catalog-sample.json").touch()
        if module == "compute_expert_proprio_stats":
            assert Path(args[args.index("--catalog-path") + 1]).is_file()

    monkeypatch.setattr(molmo_train, "_run", execute)
    with pytest.raises(FileNotFoundError):
        molmo_train.run(expert, "produce")
    for phase in ("plan", "produce", "train", "resume"):
        molmo_train.run(expert, phase)
    with pytest.raises(FileExistsError):
        molmo_train.run(expert, "plan")
    assert ("compute_expert_proprio_stats" in commands) == (expert == "action")
    (plan,) = commands["build_rolling_fragment_catalog"]
    (produce,) = commands["produce_latent_bundles"]
    assert "--one-to-one" in produce
    assert plan[plan.index("--config-name") + 1] == produce[0]
    assert int(plan[plan.index("--host-step-samples") + 1]) == 4 * int(produce[produce.index("--samples-per-chip") + 1])
    train, resume = commands["release.train"]
    assert train[:-1] == resume[:-2]
    assert train[-1] == "2"
    assert resume[-2:] == ("3", "--resume")
    assert train[train.index("--video-step") + 1] == "gs://example/weights/policy/99999"
    assert produce[produce.index("--queue-root") + 1] == f"gs://example/isolated/queue/{expert}"


@mock.patch.dict(os.environ)
def test_stop_before_plan_on_failed_stats(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPTIMIST_MOLMO_ROOT", str(tmp_path))
    monkeypatch.setenv("OPTIMIST_MOLMO_RUN", "gs://example/../bad")
    with pytest.raises(ValueError, match="dedicated"):
        molmo_train.run("action", "plan")
    monkeypatch.setenv("OPTIMIST_MOLMO_RUN", "gs://example/isolated")

    monkeypatch.setenv("OPTIMIST_MOLMO_DATA", str(tmp_path))
    with pytest.raises(ValueError, match="Cloud Storage"):
        molmo_train.run("action", "plan")
    monkeypatch.delenv("OPTIMIST_MOLMO_DATA")
    monkeypatch.setenv("OPTIMIST_MOLMO_MODEL", "gs://example/isolated/assets")

    def fail(command, *, check):
        assert check
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        molmo_train.run("action", "plan")
    assert not (tmp_path / "action/plan").exists()
