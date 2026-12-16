import dataclasses

from optimist.tpu import config
from optimist.tpu import setup


def test_setup_uses_configured_ssh_user(monkeypatch) -> None:
    ssh_calls: list[dict[str, object]] = []

    def _ssh_command(*args, **kwargs):
        ssh_calls.append(kwargs)

    monkeypatch.setattr(setup, "ssh_command", _ssh_command)
    tpu_config = dataclasses.replace(
        config.get_tpu_config("v5e-64", user="ada"),
        ssh_user="alice",
    )

    setup.setup_tpu("v5e-alice-64-0", tpu_config)

    assert ssh_calls
    assert all(call["ssh_user"] == "alice" for call in ssh_calls)


def test_setup_skips_nfs_for_local_disk_deployment(monkeypatch) -> None:
    commands: list[str] = []

    def _ssh_command(_tpu_name, _zone, command, **_kwargs):
        commands.append(command)

    monkeypatch.setattr(setup, "ssh_command", _ssh_command)
    tpu_config = config.get_tpu_config("v6e-64", user="ada", profile="us-east1-v6e-spot")

    setup.setup_tpu("v6e-ada-spot-testing-east1-64-0", tpu_config)

    assert commands
    assert not any("nfs-common" in command or "sudo mount -o rw,intr" in command for command in commands)
    assert any("ffmpeg" in command for command in commands)
