from unittest import mock

import pytest

import optimist.tpu.code_sync as _code_sync


def test_install_deps_installs_and_imports_maxdiffusion() -> None:
    with mock.patch.object(_code_sync, "ssh_command") as ssh_command:
        _code_sync.install_deps("test-tpu", "test-zone", "/remote/project", "test-project")

    # The interpreter goes onto every worker before the shared venv is synced from worker 0.
    python_install_call, sync_call = ssh_command.call_args_list
    assert "python install" in python_install_call.args[2]
    assert python_install_call.kwargs["worker"] == "all"
    command = sync_call.args[2]
    assert "uv sync --extra tpu --extra maxdiffusion --extra rlds" in command
    assert "UV_CONCURRENT_INSTALLS=" in command
    assert "from maxdiffusion.models.ltx2.transformer_ltx2_joint import JointLtxDiT" in command
    assert sync_call.kwargs["worker"] == "0"
    assert sync_call.kwargs["project"] == "test-project"


def test_install_deps_runs_on_all_workers_for_local_disks() -> None:
    with mock.patch.object(_code_sync, "ssh_command") as ssh_command:
        _code_sync.install_deps(
            "test-tpu",
            "test-zone",
            "/remote/project",
            "test-project",
            shared_filesystem=False,
        )

    assert len(ssh_command.call_args_list) == 2
    assert all(call.kwargs["worker"] == "all" for call in ssh_command.call_args_list)


def test_sync_code_targets_every_requested_worker() -> None:
    with mock.patch.object(_code_sync, "_sync_code_to_worker") as sync_worker:
        _code_sync.sync_code(
            "/local/project",
            "test-tpu",
            "test-zone",
            "/remote/project",
            "test-project",
            workers=(0, 1, 2),
        )

    assert {call.kwargs["worker"] for call in sync_worker.call_args_list} == {0, 1, 2}


def test_resolve_rsync_transport_uses_native_ssh_without_pty() -> None:
    with mock.patch.object(
        _code_sync.subprocess,
        "run",
        return_value=mock.Mock(
            stdout=(
                "Using ssh batch size of 1.\n"
                "/usr/bin/ssh -t -i /tmp/google_compute_engine "
                "-o HostKeyAlias=tpu.worker-3 ada@203.0.113.4\n"
            )
        ),
    ) as run:
        ssh_command, remote_target = _code_sync._resolve_rsync_transport(
            "test-tpu",
            "test-zone",
            "test-project",
            worker=3,
            ssh_user="ada",
        )

    assert ssh_command == ("/usr/bin/ssh -i /tmp/google_compute_engine -o HostKeyAlias=tpu.worker-3")
    assert remote_target == "ada@203.0.113.4"
    gcloud_argv = run.call_args.args[0]
    assert "--dry-run" in gcloud_argv
    assert "--worker=3" in gcloud_argv
    assert "ada@test-tpu" in gcloud_argv


def test_sync_code_to_worker_uses_resolved_remote_target() -> None:
    with (
        mock.patch.object(_code_sync, "ssh_command"),
        mock.patch.object(
            _code_sync,
            "_resolve_rsync_transport",
            return_value=("ssh -i /tmp/key", "ada@203.0.113.4"),
        ),
        mock.patch.object(_code_sync.subprocess, "run") as run,
    ):
        _code_sync._sync_code_to_worker(
            "/local/project",
            "test-tpu",
            "test-zone",
            "/remote/project",
            "test-project",
            worker=3,
        )

    rsync_args = run.call_args.args[0]
    assert rsync_args[rsync_args.index("-e") + 1] == "ssh -i /tmp/key"
    assert rsync_args[-1] == "ada@203.0.113.4:/remote/project"


@pytest.mark.parametrize("workers", [(), (0, 0), (-1,)])
def test_sync_code_rejects_invalid_worker_sets(workers) -> None:
    with pytest.raises(ValueError, match="workers"):
        _code_sync.sync_code(
            "/local/project",
            "test-tpu",
            "test-zone",
            "/remote/project",
            "test-project",
            workers=workers,
        )
