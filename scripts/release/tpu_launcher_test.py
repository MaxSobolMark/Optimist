"""Offline checks for the TPU launcher's retry, cleanup and code transfer boundaries."""

import dataclasses
import shlex
import subprocess
from unittest.mock import Mock

import pytest

from optimist.tpu import code_sync as _sync
from optimist.tpu import config as _config
from optimist.tpu import job as _job
from optimist.tpu import local_profiles_example as _profiles
from optimist.tpu import manager as _manager
from optimist.tpu.job import JobStatus
from scripts import kill_tpu_run as _stop
from scripts import run_on_tpu as _launcher

_POD = "v6e-ada-spot-8-0"


@pytest.fixture
def launcher(monkeypatch):
    """Run the launch loop against an isolated fleet. A second unexpected launch must never loop forever."""
    monkeypatch.setattr(_config, "TPU_USERS", _profiles.USERS)
    monkeypatch.setattr(_config, "TPU_DEPLOYMENTS", _profiles.DEPLOYMENTS)
    deployment = _config.get_tpu_config("v6e-8", user="ada")
    allocation = _manager.TPUAllocation(_POD, deployment, created=True)
    calls = Mock()
    calls.allocate.side_effect = [allocation, allocation]
    calls.runner.create_local_tmux_session.return_value = False
    monkeypatch.setattr(_launcher, "SlackNotifier", lambda: calls.notifier)
    monkeypatch.setattr(_launcher, "find_or_create_tpu", calls.allocate)
    monkeypatch.setattr(_launcher, "JobRunner", Mock(return_value=calls.runner))
    monkeypatch.setattr(_launcher, "_ensure_tpu_setup", Mock(return_value=True))
    monkeypatch.setattr(_launcher, "_prepare_remote_environment", Mock(return_value=True))
    monkeypatch.setattr(_launcher, "ssh_command", calls.ssh)
    monkeypatch.setattr(_manager, "get_tpu_state", calls.vm_state)
    calls.vm_state.return_value = _manager.TPU_STATE_NOT_FOUND
    monkeypatch.setattr(_manager, "describe_queued_resource", calls.queue)
    monkeypatch.setattr(_manager, "delete_queued_resource", calls.delete)
    monkeypatch.setattr(_manager.time, "sleep", calls.sleep)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected external process"))
    return calls


@pytest.mark.parametrize(("command", "retry"), [("train --overwrite", False), ("train --resume", True)])
def test_lockfile_output_is_a_failure_even_when_preemption_retry_is_enabled(launcher, command, retry):
    launcher.runner.monitor_job.side_effect = [
        JobStatus(state="failed", exit_code=7, output_tail="Failed to acquire /tmp/libtpu_lockfile"),
        JobStatus(state="completed"),
    ]
    config = _launcher.TPUJobConfig(tpu_type="v6e-8", user="ada", command=command, retry_on_preemption=retry)
    assert _launcher.run_job(config) == 7
    launcher.ssh.assert_not_called()
    launcher.runner.start_job.assert_called_once()
    launcher.runner.cleanup_local_tmux_session.assert_called_once()
    assert not launcher.notifier.notify_completion.call_args.kwargs["success"]


def test_teardown_failure_is_reported_without_masking_the_training_failure(launcher, caplog):
    launcher.runner.monitor_job.return_value = JobStatus(state="failed", exit_code=7)
    launcher.runner.kill_job.side_effect = RuntimeError("worker unavailable")
    config = _launcher.TPUJobConfig(tpu_type="v6e-8", user="ada", command="train")
    assert _launcher.run_job(config) == 7
    assert "Could not verify teardown" in caplog.text
    launcher.runner.kill_job.assert_called_once()
    launcher.runner.cleanup_local_tmux_session.assert_called_once()


def test_vanished_vm_waits_for_its_service_suspended_queue_and_rechecks_absence(launcher):
    launcher.runner.monitor_job.return_value = JobStatus(state="vanished")
    launcher.queue.side_effect = [
        {"name": f"queuedResources/{_POD}", "state": {"stateInitiator": "SERVICE", "state": state}}
        for state in ("SUSPENDING", "SUSPENDED")
    ]
    config = _launcher.TPUJobConfig(tpu_type="v6e-8", user="ada", command="train")
    assert _launcher.run_job(config) == 1
    launcher.sleep.assert_called_once()
    launcher.delete.assert_called_once_with(_POD, "europe-west4-a", "your-gcp-project")
    launcher.runner.start_job.assert_called_once()


@pytest.mark.parametrize(
    ("queue_name", "state", "initiator", "last_vm_state"),
    [
        (_POD, "SUSPENDED", "USER", _manager.TPU_STATE_NOT_FOUND),
        (_POD, "ACTIVE", "SERVICE", _manager.TPU_STATE_NOT_FOUND),
        ("v6e-ada-spot-8-1", "SUSPENDED", "SERVICE", _manager.TPU_STATE_NOT_FOUND),
        (_POD, "SUSPENDED", "SERVICE", "READY"),
        (_POD, "SUSPENDED", "SERVICE", _manager.TPU_STATE_UNKNOWN),
    ],
)
def test_vanished_vm_is_insufficient_authority_to_destroy_a_queue(
    launcher, queue_name, state, initiator, last_vm_state
):
    launcher.runner.monitor_job.return_value = JobStatus(state="vanished")
    launcher.vm_state.side_effect = [_manager.TPU_STATE_NOT_FOUND, last_vm_state]
    launcher.queue.return_value = {"name": queue_name, "state": {"state": state, "stateInitiator": initiator}}
    config = _launcher.TPUJobConfig(tpu_type="v6e-8", user="ada", command="train")
    assert _launcher.run_job(config) == 1
    launcher.delete.assert_not_called()


@pytest.mark.parametrize("name", ["v6e-bob-spot-8-0", "v6e-ada-8-0", "v6e-ada-spot-32-0"])
def test_vanished_queue_cleanup_stays_in_the_owners_spot_namespace(launcher, name):
    deployment = _config.get_tpu_config("v6e-8", user="ada")
    launcher.allocate.side_effect = [_manager.TPUAllocation(name, deployment, created=True)]
    launcher.runner.monitor_job.return_value = JobStatus(state="vanished")
    launcher.queue.return_value = {"name": name, "state": {"state": "SUSPENDED", "stateInitiator": "SERVICE"}}
    config = _launcher.TPUJobConfig(tpu_type="v6e-8", user="ada", command="train", allow_foreign_pod=True)
    assert _launcher.run_job(config) == 1
    launcher.delete.assert_not_called()


def test_retry_reallocates_the_same_name_without_eager_queue_cleanup(launcher):
    launcher.runner.monitor_job.side_effect = [JobStatus(state="vanished"), JobStatus(state="completed")]
    config = _launcher.TPUJobConfig(tpu_type="v6e-8", user="ada", command="train --resume", retry_on_preemption=True)
    assert _launcher.run_job(config) == 0
    assert launcher.allocate.call_args.args[0].tpu_name == _POD
    assert [call.args[0] for call in launcher.runner.start_job.call_args_list] == ["train --resume"] * 2
    launcher.delete.assert_not_called()


@pytest.mark.parametrize("preview", [True, False])
def test_sync_never_changes_remote_permissions_and_preview_creates_nothing(monkeypatch, tmp_path, preview):
    ssh = Mock(return_value=subprocess.CompletedProcess([], 0, "NEED", ""))
    monkeypatch.setattr(_sync, "ssh_command", ssh)
    monkeypatch.setattr(_sync, "_resolve_rsync_transport", lambda *a, **k: ("ssh", "worker"))
    rsync = Mock()
    monkeypatch.setattr(subprocess, "run", rsync)
    _sync.sync_code(tmp_path, _POD, "zone", "/nfs/ada/project", "project", dry_run=preview)
    if preview:
        ssh.assert_not_called()
    else:
        ssh.assert_called_once()
        assert ssh.call_args.args[2] == "mkdir -p -- /nfs/ada/project"
    rsync.assert_called_once()
    command = rsync.call_args.args[0]
    assert ("-n" in command) == preview
    assert "--exclude=.netrc" in command
    assert command[-1] == "worker:/nfs/ada/project"


@pytest.mark.parametrize("owner", ["", "123", "ada-team", "ada-spot", "a da", "ADA"])
def test_ambiguous_resource_owners_cannot_create_a_profile(owner):
    with pytest.raises(ValueError, match="resource_owner"):
        dataclasses.replace(_profiles.USERS["ada"], resource_owner=owner)


def test_lookalike_pods_are_not_reused_or_cleaned_up(launcher, monkeypatch):
    fleet = [
        {"name": f"{_POD}-extra", "acceleratorType": "v6e-8"},
        {"name": "v6e-ada-spot-8-team", "acceleratorType": "v6e-8"},
        {"name": _POD, "acceleratorType": "v6e-80"},
    ]
    monkeypatch.setattr(_manager, "list_tpus", lambda *a: [dict(vm, state="READY") for vm in fleet])
    monkeypatch.setattr(_manager, "is_tpu_available", launcher.probe)
    assert _manager.find_available_tpu("v6e-8", user="ada") is None
    launcher.probe.assert_not_called()

    monkeypatch.setattr(_manager, "list_tpus", lambda *a: [dict(vm, state="PREEMPTED") for vm in fleet])
    queues = [{"name": vm["name"], "state": {"state": "SUSPENDED"}} for vm in fleet[:2]]
    monkeypatch.setattr(_manager, "list_queued_resources", lambda *a, **kw: queues)
    monkeypatch.setattr(_manager, "delete_tpu_vm", launcher.remove)
    _manager.cleanup_preempted("v6e-8", user="ada")
    launcher.remove.assert_not_called()
    launcher.delete.assert_not_called()


@pytest.fixture
def stop(monkeypatch, launcher):
    monkeypatch.setattr(_config, "TPU_PROFILES", _profiles.PROFILES)
    monkeypatch.setattr(_stop, "describe_tpu", launcher.describe)
    monkeypatch.setattr(_stop, "kill_local_tmux_sessions_for_tpu", launcher.mirrors)
    monkeypatch.setattr(_job, "ssh_command", launcher.ssh)
    launcher.describe.return_value = {
        "name": f"projects/project/locations/europe-west4-a/nodes/{_POD}",
        "acceleratorType": "v6e-8",
        "state": "READY",
        "networkEndpoints": [{}],
    }
    launcher.mirrors.return_value = 1
    launcher.ssh.return_value = subprocess.CompletedProcess([], 0, "TPU_JOB_STOPPED=worker0\n", "")
    return launcher


@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("v6e-bob-spot-8-0", None),
        ("v6e-bob-spot-8-0", "v6e-8"),
        ("v4-64-0", "v4-64"),
        ("v6e-ada-spot-8-0-extra", "v6e-8"),
        (_POD, "v6e-80"),
    ],
)
def test_stop_requires_the_exact_owner_and_shape_even_with_an_explicit_type(stop, name, shape):
    assert _stop.kill_run(_stop.KillTPURunConfig(user="ada", tpu_name=name, tpu_type=shape)) != 0
    stop.describe.assert_not_called()
    stop.ssh.assert_not_called()
    stop.mirrors.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [None, {"state": "UNKNOWN"}, {"name": _POD + "1"}, {"acceleratorType": "v6e-80"}, {"networkEndpoints": []}],
)
def test_stop_requires_a_verified_live_target_before_ssh(stop, change):
    stop.describe.return_value = None if change is None else stop.describe.return_value | change
    assert _stop.kill_run(_stop.KillTPURunConfig(user="ada", tpu_name=_POD)) != 0
    stop.ssh.assert_not_called()
    stop.mirrors.assert_not_called()


def test_stop_validates_all_workers_for_an_owned_profile_and_accelerator_alias(stop):
    name = "v5e-ada-spot-16"
    stop.describe.return_value.update(name=name, acceleratorType="v5litepod-16", networkEndpoints=[{}] * 4)
    replies = "".join(f"TPU_JOB_STOPPED=worker{i}\n" for i in range(4))
    stop.ssh.return_value = subprocess.CompletedProcess([], 0, replies, "")
    config = _stop.KillTPURunConfig(user="ada", tpu_name=name, tpu_profile="europe-v5e-spot")
    assert _stop.kill_run(config) == 0
    stop.describe.assert_called_once_with(name, "europe-west4-b", "your-gcp-project")
    stop.ssh.assert_called_once()
    assert stop.ssh.call_args.kwargs["worker"] == "all"
    assert stop.ssh.call_args.kwargs["check"] is False
    stop.mirrors.assert_called_once_with(name)


@pytest.mark.parametrize(("status", "hosts"), [(255, [0, 1, 2, 3]), (1, []), (0, [0, 1, 2]), (0, [0, 1, 1, 3])])
def test_failed_or_incomplete_stop_never_replays_or_removes_local_mirrors(stop, status, hosts):
    name = "v6e-ada-16-1"
    stop.describe.return_value.update(name=name, acceleratorType="v6e-16", networkEndpoints=[{}] * 4)
    replies = "".join(f"TPU_JOB_STOPPED=worker{i}\n" for i in hosts)
    stop.ssh.return_value = subprocess.CompletedProcess([], status, replies, "")
    assert _stop.kill_run(_stop.KillTPURunConfig(user="ada", tpu_name=name)) != 0
    stop.ssh.assert_called_once()
    stop.mirrors.assert_not_called()


@pytest.mark.parametrize(
    ("scenario", "sent_stop", "success"),
    [
        ("managed", True, True),
        ("other_session", False, True),
        ("unrecognized_wrapper", False, False),
        ("multiple_windows", False, False),
        ("probe_error", False, False),
        ("malformed_list", False, False),
        ("no_server", False, True),
        ("failed_kill", True, False),
        ("survivor", True, False),
        ("ambiguous_orphan", False, False),
    ],
)
def test_worker_stop_only_terminates_the_exact_managed_session(monkeypatch, scenario, sent_stop, success):
    """Run the emitted Bash against fake commands. An empty PATH keeps it isolated from any real tmux server."""
    runner = _job.JobRunner(_POD, "zone", "project", "/tmp/project")
    ssh = Mock(return_value=subprocess.CompletedProcess([], 0, "TPU_JOB_IDLE=worker0", ""))
    monkeypatch.setattr(runner, "_ssh", ssh)
    runner.start_job("python scripts/train_value_function.py recipe")
    launch = shlex.split(ssh.call_args.args[0])
    wrapper = launch[launch.index("-s") + 2]
    ssh.return_value = subprocess.CompletedProcess([], 0, "TPU_JOB_STOPPED=worker0", "")
    runner.kill_job()
    shell, flag, script, *args = shlex.split(ssh.call_args.args[0])
    mock_commands = r"""
awk_path=$(command -v awk)
PATH=
running=yes
hostname() { echo worker0; }
sleep() { :; }
ps() { if [[ "$scenario" == ambiguous_orphan ]]; then echo "123 python3.12 python -m scripts.train_value_function"; fi; }
awk() { "$awk_path" "$@"; }
tmux() {
    case "$1" in
        list-sessions)
            if [[ "$scenario" == probe_error ]]; then echo "permission denied" >&2; return 1; fi
            if [[ "$scenario" == no_server ]]; then echo "no server running on /tmp/socket" >&2; return 1; fi
            if [[ "$scenario" == malformed_list ]]; then echo incomplete; return 0; fi
            echo '$1 job-extra'
            if [[ "$running" == yes && "$scenario" != other_session && "$scenario" != ambiguous_orphan ]]; then
                echo '$2 job'
            fi ;;
        list-panes)
            case "$scenario" in
                unrecognized_wrapper) echo "1:1:another process" ;;
                multiple_windows) echo "2:1:$wrapper" ;;
                *) echo "1:1:$wrapper" ;;
            esac ;;
        kill-session)
            echo "stop $3" >&2
            if [[ "$scenario" == failed_kill ]]; then return 1; fi
            if [[ "$scenario" != survivor ]]; then running=no; fi ;;
        *) return 1 ;;
    esac
}
"""
    result = subprocess.run(
        [shell, flag, mock_commands + script, *args],
        env={"scenario": scenario, "wrapper": wrapper},
        capture_output=True,
        text=True,
        check=False,
    )
    assert [line for line in result.stderr.splitlines() if line.startswith("stop ")] == (
        ["stop $2"] if sent_stop else []
    )
    assert (result.returncode == 0) == success, result.stderr
    assert ("TPU_JOB_STOPPED=worker0" in result.stdout) == success
