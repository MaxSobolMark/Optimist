import dataclasses
import json
import pathlib

import pytest

from apps.planner_harness import config as _config
from apps.planner_harness import launcher
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import settings as _settings

RIGS_DIR = pathlib.Path(__file__).with_name("rigs")


def _rig(**client_changes) -> _config.Rig:
    rig = _config.load_rig(RIGS_DIR / "example.json")
    servers = (
        _config.Server(name="local", address="10.0.0.5:8016"),
        _config.Server(name="tunnelled", address="127.0.0.1:8018", candidates=4, values=True, forward=True),
    )
    return dataclasses.replace(
        rig,
        client=dataclasses.replace(rig.client, **client_changes),
        servers=servers,
        default_server="local",
        levels=(),
    )


@pytest.fixture
def scripted_catalog():
    providers.set_catalog({"scripted": providers.Scripted("scripted", model="scripted-model")})
    yield
    providers.set_catalog({})


def test_rig_options_take_the_servers_best_of_n_unless_overridden():
    rig = _rig()
    assert launcher.rig_options(rig, "tunnelled").candidates == 4
    assert launcher.rig_options(rig, "tunnelled", candidates=2).candidates == 2
    assert launcher.rig_options(rig, "local").candidates == 1
    with pytest.raises(ValueError, match="returns no values"):
        launcher.rig_options(rig, "local", candidates=2)
    with pytest.raises(ValueError, match="1 to 16"):
        launcher.rig_options(rig, "local", candidates=0)


def test_harness_environment_names_the_forwarded_server_on_the_rigs_localhost():
    rig = _rig()
    options = launcher.rig_options(rig, "tunnelled")
    settings = _settings.Settings(planner="scripted", checker="scripted")
    environment = launcher.client_environment(rig, options, settings, socket="/tmp/s.sock", run_id="run", task="Fold.")
    assert environment["HARNESS_SERVER_ADDRESS"] == "127.0.0.1:8018"
    assert environment["HARNESS_CANDIDATES"] == "4"
    assert "HARNESS_PICK" not in environment
    assert environment["HARNESS_TASK"] == "Fold."
    assert environment["HARNESS_CHECKER_LAYOUT"] == rig.camera_descriptions["all"]
    assert environment["HARNESS_RIG_CHECKER"] == "0"
    assert json.loads(environment["HARNESS_SERVERS"])["local"]["address"] == "10.0.0.5:8016"
    assert json.loads(environment["HARNESS_ARMS"]) == rig.arms.to_json()
    assert rig.arms.right_base.position == (0.0, -0.75, 0.0)


def test_remote_invocation_forwards_the_socket_and_forwarded_servers_over_ssh():
    rig = _rig(ssh="lab@robot-pc", args=("family",))
    argv = launcher.client_invocation(
        rig, "live", {"A": "1"}, local_socket="/tmp/local.sock", remote_socket="/tmp/remote.sock", interactive=False
    )
    assert argv[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes"]
    assert argv[5:7] == ["-R", "/tmp/remote.sock:/tmp/local.sock"]
    assert argv[7:9] == ["-R", "127.0.0.1:8018:127.0.0.1:8018"]
    assert "lab@robot-pc" in argv
    remote_command = argv[-1]
    assert remote_command.startswith("env A=1 ")
    assert remote_command.endswith("live family")


def test_local_invocation_runs_the_client_directly_with_its_mode_and_args():
    rig = _rig(args=("family",))
    argv = launcher.client_invocation(
        rig, "reset", {"A": "1"}, local_socket=None, remote_socket=None, interactive=False
    )
    assert argv[:2] == ["env", "A=1"]
    assert argv[-2:] == ["reset", "family"]
    assert "{python}" not in " ".join(argv)


def test_operator_instructions_reach_the_planners_system_guide(scripted_catalog):
    from apps.planner_harness.planner import guide

    guide.configure("YAM", "The rig client supplies three RGB views.")
    args = launcher.build_parser().parse_args(
        ["live", "--rig", str(RIGS_DIR / "example.json"), "--task", "Fold the towel.", "--planner", "scripted",
         "--checker", "scripted", "--instructions", "Prefer a hand-over to a long reach."]
    )  # fmt: skip
    settings = launcher.initial_settings(args, _rig())

    assert settings.instructions == "Prefer a hand-over to a long reach."
    assert guide.system_guide(settings).endswith("follow them:\nPrefer a hand-over to a long reach.")
    assert "from the robot's operator" not in guide.system_guide(dataclasses.replace(settings, instructions="  "))
    assert "instructions" in _settings.REBUILD_FIELDS
