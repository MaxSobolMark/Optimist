import base64
from pathlib import Path
import re
import shlex
import subprocess
from subprocess import CompletedProcess

import pytest

from optimist.tpu.adopt import JobManifest
import optimist.tpu.job as _job


def _run_capture_snippet(command: str, tmp_path: Path) -> tuple[int, str]:
    log_file = tmp_path / "job.log"
    diagnostic_log = tmp_path / "diagnostic.log"
    exit_code_file = tmp_path / "exit_code"
    snippet = _job._build_run_and_capture_command(
        command,
        log_file=str(log_file),
        diagnostic_log_expr=str(diagnostic_log),
        exit_code_file=str(exit_code_file),
    )

    subprocess.run(["bash", "-c", "ps() { :; }\n" + snippet], check=True)
    return int(exit_code_file.read_text().strip()), log_file.read_text()


def test_pipe_head_failure_is_recorded_as_failed(tmp_path: Path) -> None:
    recorded_exit_code, _ = _run_capture_snippet("false | tee /dev/null", tmp_path)
    assert recorded_exit_code != 0


def test_exact_exit_code_is_preserved(tmp_path: Path) -> None:
    recorded_exit_code, _ = _run_capture_snippet("bash -c 'exit 7'", tmp_path)
    assert recorded_exit_code == 7


def test_combined_output_is_captured_to_log(tmp_path: Path) -> None:
    recorded_exit_code, log = _run_capture_snippet("echo to_stdout; echo to_stderr 1>&2", tmp_path)
    assert recorded_exit_code == 0
    assert "to_stdout" in log
    assert "to_stderr" in log


def _record_launch(commands: list[str], command: str) -> CompletedProcess[str]:
    commands.append(command)
    return CompletedProcess([], 0, "TPU_JOB_IDLE=worker0", "")


def test_start_job_exports_configured_environment(monkeypatch) -> None:
    ssh_commands: list[str] = []

    def _ssh_command(_tpu_name, _zone, command, **_kwargs):
        return _record_launch(ssh_commands, command)

    monkeypatch.setattr(_job, "ssh_command", _ssh_command)
    runner = _job.JobRunner(
        "test-tpu",
        "test-zone",
        "test-project",
        "/nfs/shared/project",
        num_workers=1,
    )

    runner.start_job(
        "python train.py",
        environment={
            "OPTIMIST_DATA_HOME": "/nfs/shared/cache/optimist_assets",
            "JAX_COMPILATION_CACHE_DIR": "/nfs/shared/cache/jax_compilation",
        },
    )

    launch_command = ssh_commands[-1]
    assert "export OPTIMIST_DATA_HOME=/nfs/shared/cache/optimist_assets" in launch_command
    assert "export JAX_COMPILATION_CACHE_DIR=/nfs/shared/cache/jax_compilation" in launch_command
    assert launch_command.index("JAX_COMPILATION_CACHE_DIR") < launch_command.index("python train.py")
    assert launch_command.index("OPTIMIST_DATA_HOME") < launch_command.index("python train.py")


def test_share_compilation_cache_opens_the_cache_to_every_user_and_probes_it(monkeypatch) -> None:
    ssh_calls: list[tuple[str, str]] = []

    def _ssh_command(_tpu_name, _zone, command, **kwargs):
        ssh_calls.append((command, kwargs["worker"]))

    monkeypatch.setattr(_job, "ssh_command", _ssh_command)
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/nfs/shared/project", num_workers=4)

    runner.share_compilation_cache("/nfs/shared/cache/jax_compilation")

    [(command, worker)] = ssh_calls
    assert worker == "all"
    assert "sudo chmod 0777 /nfs/shared/cache/jax_compilation" in command
    assert "-exec chmod a+r" in command
    # Other workers' probes vanish under a concurrent find, which would fail the whole launch.
    assert "! -name '.write_probe_*'" in command
    assert "-ignore_readdir_race" in command
    assert command.index("chmod 0777") < command.index("touch $probe")


def test_start_job_uses_user_scoped_worker_state(monkeypatch) -> None:
    ssh_commands: list[str] = []

    def _ssh_command(_tpu_name, _zone, command, **_kwargs):
        return _record_launch(ssh_commands, command)

    monkeypatch.setattr(_job, "ssh_command", _ssh_command)
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project")

    runner.start_job("python train.py")

    state_dir = "$HOME/.cache/optimist_tpu_job/test-tpu"
    assert f"mkdir -p {state_dir}" in ssh_commands[1]
    assert f"{state_dir}/exit_code" in ssh_commands[1]
    assert f"{state_dir}/output.log" in ssh_commands[1]
    assert f"{state_dir}/launch_started" in ssh_commands[1]


def test_start_job_rejects_invalid_environment_variable_name(monkeypatch) -> None:
    monkeypatch.setattr(_job, "ssh_command", lambda *_args, **_kwargs: pytest.fail("must fail before SSH"))
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/nfs/shared/project")

    with pytest.raises(ValueError, match="Invalid environment variable"):
        runner.start_job("python train.py", environment={"INVALID-NAME": "value"})


def test_job_runner_uses_configured_ssh_user(monkeypatch) -> None:
    ssh_calls: list[dict[str, object]] = []

    def _ssh_command(*_args, **kwargs):
        ssh_calls.append(kwargs)
        return CompletedProcess([], 0, "TPU_JOB_STOPPED=worker-0", "")

    monkeypatch.setattr(_job, "ssh_command", _ssh_command)
    runner = _job.JobRunner(
        "test-tpu",
        "test-zone",
        "test-project",
        "/nfs/shared/project",
        ssh_user="alice",
    )

    runner.kill_job()

    assert ssh_calls
    assert all(call["ssh_user"] == "alice" for call in ssh_calls)


def _gcloud_ssh_client_process_line(pid: int, remote_command: str) -> str:
    """The `ps -o pid=,comm=,args=` line of the gcloud client `ssh_command` runs to carry ``remote_command``."""
    remote_command_on_one_line = " ".join(remote_command.split())
    return (
        f"{pid} python3 /usr/bin/python3 -S /usr/lib/google-cloud-sdk/lib/gcloud.py --project p compute tpus tpu-vm "
        f"ssh test-tpu --zone z --worker=all --command={remote_command_on_one_line}"
    )


def _start_job_remote_command(monkeypatch, training_command: str) -> str:
    """The remote command with which `JobRunner.start_job` starts ``training_command`` in the `job` session."""
    ssh_commands: list[str] = []
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/nfs/shared/project", num_workers=1)
    monkeypatch.setattr(runner, "_ssh", lambda command, **_kwargs: _record_launch(ssh_commands, command))
    runner.start_job(training_command, environment={})
    return ssh_commands[-1]


def test_session_status_probe_has_bounded_ssh_timeout(monkeypatch) -> None:
    ssh_timeouts: list[float | None] = []

    def _ssh_command(*_args, timeout=None, **_kwargs):
        ssh_timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd="gcloud ssh", timeout=timeout)

    monkeypatch.setattr(_job, "ssh_command", _ssh_command)
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/nfs/shared/project")

    assert runner._probe_session("job", ssh_retries=1) == "unknown"
    assert ssh_timeouts == [_job._SESSION_STATUS_SSH_TIMEOUT_SECONDS]


def test_session_status_probe_stays_live_while_any_worker_runs(monkeypatch) -> None:
    stdout = "\n".join(["TPU_JOB_SESSION_RUNNING"] * 7 + ["TPU_JOB_SESSION_STOPPED"])
    monkeypatch.setattr(
        _job,
        "ssh_command",
        lambda *_args, **_kwargs: CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    runner = _job.JobRunner(
        "test-tpu",
        "test-zone",
        "test-project",
        "/local/project",
        num_workers=8,
    )

    assert runner._probe_session("job", ssh_retries=1) == "running"


def test_session_status_probe_stops_when_every_worker_stops(monkeypatch) -> None:
    stdout = "\n".join(["TPU_JOB_SESSION_STOPPED"] * 8)
    monkeypatch.setattr(
        _job,
        "ssh_command",
        lambda *_args, **_kwargs: CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project", num_workers=8)

    assert runner._probe_session("job", ssh_retries=1) == "stopped"


def test_monitor_waits_for_staggered_worker_completion(monkeypatch) -> None:
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project", num_workers=8)
    exit_codes = iter((None, 0))
    monkeypatch.setattr(_job, "get_tpu_state", lambda *args: "READY")
    monkeypatch.setattr(runner, "_confirm_preemption", lambda: False)
    monkeypatch.setattr(runner, "_get_exit_code", lambda: next(exit_codes))
    monkeypatch.setattr(runner, "_probe_session", lambda _session_name: "running")
    monkeypatch.setattr(runner, "get_output", lambda _session_name: "all done")
    monkeypatch.setattr(_job.time, "sleep", lambda _seconds: None)

    status = runner.monitor_job(poll_interval=0)

    assert status == _job.JobStatus(state="completed", exit_code=0, output_tail="all done")


def test_exit_code_wait_retries_incomplete_all_worker_probe(monkeypatch) -> None:
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project", num_workers=8)
    exit_codes = iter((None, None, 0))
    monkeypatch.setattr(runner, "_get_exit_code", lambda: next(exit_codes))
    monkeypatch.setattr(_job.time, "sleep", lambda _seconds: None)

    assert runner._wait_for_exit_code(max_wait=60, poll_interval=0) == 0


def test_preemption_confirmation_rejects_transient_control_plane_state(monkeypatch) -> None:
    observations = iter((True, False))
    sleeps = []
    monkeypatch.setattr(_job, "is_tpu_preempted", lambda *_args: next(observations))
    monkeypatch.setattr(_job.time, "sleep", sleeps.append)
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project")

    assert not runner._confirm_preemption(checks=3, poll_interval=2)
    assert sleeps == [2]


def test_preemption_confirmation_requires_consecutive_observations(monkeypatch) -> None:
    monkeypatch.setattr(_job, "is_tpu_preempted", lambda *_args: True)
    monkeypatch.setattr(_job.time, "sleep", lambda _seconds: None)
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project")

    assert runner._confirm_preemption(checks=3, poll_interval=0)


def test_confirmed_live_sessions_override_control_plane_preemption(monkeypatch) -> None:
    stdout = "\n".join(["TPU_JOB_SESSION_RUNNING"] * 8)
    monkeypatch.setattr(
        _job,
        "ssh_command",
        lambda *_args, **_kwargs: CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project", num_workers=8)

    assert runner._session_is_confirmed_running("job")


def test_incomplete_session_probe_does_not_override_preemption(monkeypatch) -> None:
    stdout = "\n".join(["TPU_JOB_SESSION_RUNNING"] * 7)
    monkeypatch.setattr(
        _job,
        "ssh_command",
        lambda *_args, **_kwargs: CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    runner = _job.JobRunner("test-tpu", "test-zone", "test-project", "/local/project", num_workers=8)

    assert not runner._session_is_confirmed_running("job")


def test_exit_code_probe_returns_failure_from_any_worker(monkeypatch) -> None:
    stdout = "\n".join(["TPU_JOB_EXIT_CODE=missing"] * 7 + ["TPU_JOB_EXIT_CODE=1"])
    monkeypatch.setattr(
        _job,
        "ssh_command",
        lambda *_args, **_kwargs: CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=""),
    )
    runner = _job.JobRunner(
        "test-tpu",
        "test-zone",
        "test-project",
        "/local/project",
        num_workers=8,
    )

    assert runner._get_exit_code() == 1


def _mirror_runner(monkeypatch, num_workers: int, ssh_user: str | None = None) -> _job.JobRunner:
    monkeypatch.setattr(_job.os, "getpid", lambda: 4242)
    return _job.JobRunner(
        "tpu-1",
        "europe-west4-b",
        "proj",
        "/work",
        num_workers=num_workers,
        ssh_user=ssh_user,
    )


def test_worker_mirror_falls_back_to_gcloud_when_ips_unavailable(monkeypatch) -> None:
    direct_kwargs: list[dict] = []
    monkeypatch.setattr(
        _job, "direct_worker_ssh_commands", lambda *args, **kwargs: direct_kwargs.append(kwargs) and None
    )
    runner = _mirror_runner(monkeypatch, num_workers=2, ssh_user="ada")

    commands = runner._worker_mirror_ssh_commands("tmux attach-session -t job")

    # The direct path is given the worker count, so it can reject a stale per-worker IP list.
    assert direct_kwargs == [{"num_workers": 2, "ssh_user": "ada"}]

    assert commands == [
        "gcloud compute tpus tpu-vm ssh ada@tpu-1 --zone=europe-west4-b --project=proj "
        "--worker=0 -- tmux attach-session -t job",
        "gcloud compute tpus tpu-vm ssh ada@tpu-1 --zone=europe-west4-b --project=proj "
        "--worker=1 -- tmux attach-session -t job",
    ]


def _capture_launch_command(monkeypatch, command: str) -> str:
    """Return the tmux launch command ``start_job`` would SSH to the pod.

    ``JobRunner.__init__`` only assigns attributes, so the runner can be built
    without touching gcloud; stubbing ``_ssh`` keeps the pre-launch checks
    inert while recording every command.
    """
    sent_commands: list[str] = []
    monkeypatch.setattr(_job.JobRunner, "_ssh", lambda self, cmd, **kwargs: _record_launch(sent_commands, cmd))
    runner = _job.JobRunner(
        tpu_name="test-tpu",
        zone="us-central1-b",
        project="test-project",
        working_dir="/nfs/test/batch_value_learning",
    )
    runner.start_job(command)
    launch_commands = [cmd for cmd in sent_commands if "tmux new-session" in cmd]
    assert len(launch_commands) == 1
    return launch_commands[0]


def test_preamble_disables_implicit_uv_sync(monkeypatch) -> None:
    """A bare ``uv run`` in the user command would otherwise re-sync the venv to the
    default dependency set, pruning the extras the installer put there (measured: a
    dropped nvidia-npp-cu12 killed torchcodec at batch 0, dropped libtpu fell back to
    CPU, and 8 concurrent worker re-syncs raced the shared-NFS venv)."""
    launch_command = _capture_launch_command(monkeypatch, "uv run scripts/train_value_function.py")
    assert "export UV_NO_SYNC=1" in launch_command


def test_preamble_puts_the_venv_npp_lib_dir_on_the_loader_path(monkeypatch) -> None:
    """torchcodec's CUDA build needs `libnppicc.so.12` from the venv's nvidia-npp-cu12,
    which the loader cannot find on its own (no RUNPATH, no torch preload). The path is
    composed from the runner's working_dir, and any pre-existing LD_LIBRARY_PATH is kept.

    The export must stay inside the directory guard: with nullglob off a glob that
    matches nothing stays literal, so dropping the guard would put an unexpanded
    pattern on the loader path of every job that has no NPP wheel installed."""
    launch_command = _capture_launch_command(monkeypatch, "uv run scripts/train_value_function.py")
    assert "/nfs/test/batch_value_learning/.venv/lib/python3.*/site-packages/nvidia/npp/lib" in launch_command
    assert (
        'if [ -d "$npp_lib_dir" ]; then export LD_LIBRARY_PATH="$npp_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
        in launch_command
    )


def test_preamble_does_not_hardcode_a_python_version(monkeypatch) -> None:
    """The venv's interpreter version is whatever the installer picked, so the NPP lib
    dir must be globbed on the worker. Without this, a hardcoded `python3.11` sitting
    beside the glob would still satisfy the substring check above. Scoped to the loop
    header so a user command that legitimately names an interpreter can't fail it."""
    launch_command = _capture_launch_command(monkeypatch, "uv run scripts/train_value_function.py")
    npp_loop_header = re.search(r"for npp_lib_dir in .*?; do", launch_command)
    assert npp_loop_header is not None
    assert not re.search(r"python3\.\d", npp_loop_header.group())


def test_preamble_exports_precede_the_user_command(monkeypatch) -> None:
    """The exports must be set before the user command runs, not merely present
    somewhere in the launch string."""
    launch_command = _capture_launch_command(monkeypatch, "SENTINEL_USER_COMMAND")
    for export in (
        "export UV_NO_SYNC=1",
        "export PYTHONUNBUFFERED=1",
        "export OTEL_SDK_DISABLED=true",
        "export LD_LIBRARY_PATH=",
    ):
        assert launch_command.index(export) < launch_command.index("SENTINEL_USER_COMMAND")


def test_alarm_fires_once_at_the_threshold_then_periodically() -> None:
    """A sustained outage must not emit one alarm per poll.

    The streak is reported every poll in the log; Slack gets the first crossing and then
    a repeat cadence, so a multi-hour credential expiry stays legible.
    """
    assert _job.should_alarm_on_unknown_streak(9, first_alarm_at=10, repeat_every=20) is False
    assert _job.should_alarm_on_unknown_streak(10, first_alarm_at=10, repeat_every=20) is True
    assert _job.should_alarm_on_unknown_streak(11, first_alarm_at=10, repeat_every=20) is False
    assert _job.should_alarm_on_unknown_streak(30, first_alarm_at=10, repeat_every=20) is True


class _RecordingNotifier:
    """Minimal SlackNotifier stand-in that records the alarms raised."""

    def __init__(self):
        self.errors = []

    def notify_error(self, tpu_name, error, command):
        self.errors.append((tpu_name, error, command))
        return True


def _monitor_runner(monkeypatch, *, tpu_states, probes=None, exit_codes=(0,), notifier=None):
    """Build a JobRunner whose cloud and SSH probes replay canned answers.

    `_confirm_preemption` and `_session_is_confirmed_running` are THEIRS' contradiction
    check, layered onto the state machine these tests exercise: `_confirm_preemption` is
    stubbed to read the SAME state `get_tpu_state` just produced (so the two can never
    disagree about which poll they are looking at), and `_session_is_confirmed_running`
    defaults to "no live session found" so a confirmed PREEMPTED state actually resolves
    to `preempted` rather than being second-guessed by a real (unstubbed) SSH probe.
    """
    runner = _job.JobRunner("tpu-x", "zone-x", "project-x", "/home/u/repo", notifier, num_workers=1)
    state_iter = iter(tpu_states)
    last_state = [None]

    def _next_state(*args, **kwargs):
        last_state[0] = next(state_iter)
        return last_state[0]

    monkeypatch.setattr(_job, "get_tpu_state", _next_state)
    monkeypatch.setattr(_job.JobRunner, "_confirm_preemption", lambda self, **kwargs: last_state[0] == "PREEMPTED")
    monkeypatch.setattr(_job.JobRunner, "_session_is_confirmed_running", lambda self, *a, **k: False)
    if probes is not None:
        probe_iter = iter(probes)
        monkeypatch.setattr(_job.JobRunner, "_probe_session", lambda self, *a, **k: next(probe_iter))
    exit_code_iter = iter(exit_codes)
    monkeypatch.setattr(_job.JobRunner, "_get_exit_code", lambda self: next(exit_code_iter))
    monkeypatch.setattr(_job.JobRunner, "get_output", lambda self, *a, **k: "")
    monkeypatch.setattr(_job.time, "sleep", lambda _: None)
    return runner


def test_unreadable_tpu_state_never_ends_the_run(monkeypatch) -> None:
    """An unreadable state is not a verdict: the monitor keeps polling through it.

    Returning a terminal status here would hand the retry path a preemption that never
    happened, and it would delete a pod that is alive and training.
    """
    runner = _monitor_runner(monkeypatch, tpu_states=[_job.TPU_STATE_UNKNOWN] * 3 + ["PREEMPTED"], probes=[])
    assert runner.monitor_job(poll_interval=0).state == "preempted"


def test_deleted_pod_is_reported_vanished(monkeypatch) -> None:
    """A pod the API says is gone is confirmed dead, and distinct from a preemption.

    Previously a missing pod and an unreachable API both surfaced as None, so the monitor
    polled a nonexistent TPU indefinitely instead of reporting anything.
    """
    runner = _monitor_runner(monkeypatch, tpu_states=[_job.TPU_STATE_NOT_FOUND], probes=[])
    assert runner.monitor_job(poll_interval=0).state == "vanished"


def test_blind_polls_alarm_but_take_no_action(monkeypatch) -> None:
    """Ten consecutive blind polls raise exactly one alarm, and change nothing else."""
    notifier = _RecordingNotifier()
    runner = _monitor_runner(
        monkeypatch, tpu_states=[_job.TPU_STATE_UNKNOWN] * 12 + ["PREEMPTED"], probes=[], notifier=notifier
    )
    assert runner.monitor_job(poll_interval=0).state == "preempted"
    assert len(notifier.errors) == 1
    assert "blind" in notifier.errors[0][1]


def test_unreachable_session_probe_does_not_end_the_run(monkeypatch) -> None:
    """A pod that answers READY while SSH is down is ambiguous, not finished.

    The probe used to report "running" when every SSH attempt failed, which kept a blip
    from being misread as a crash but also hid a permanently unreachable pod forever.
    Reporting "unknown" keeps both properties: no false completion, no false health.
    """
    runner = _monitor_runner(
        monkeypatch,
        tpu_states=["READY"] * 4,
        probes=["unknown", "unknown", "unknown", "stopped"],
        # Consumed once per outer poll (always) plus once more inside _wait_for_exit_code
        # after the probe finally reports "stopped".
        exit_codes=(None, None, None, None, 0),
    )
    status = runner.monitor_job(poll_interval=0)
    assert status.state == "completed"
    assert status.exit_code == 0


def _captured_manifest(monkeypatch, command: str) -> JobManifest:
    """Round-trip the manifest `start_job` writes, by decoding the SSH command it sends."""
    sent_commands: list[str] = []
    monkeypatch.setattr(_job.JobRunner, "_ssh", lambda self, cmd, **kwargs: _record_launch(sent_commands, cmd))
    runner = _job.JobRunner("tpu-x", "zone-x", "project-x", "/home/u/repo")
    runner.start_job(command)
    writes = [cmd for cmd in sent_commands if "base64 -d" in cmd]
    assert len(writes) == 1
    encoded = re.search(r"printf '%s' '([A-Za-z0-9+/=]+)'", writes[0])
    assert encoded is not None, f"manifest write was not base64-quoted: {writes[0]}"
    return JobManifest.from_json(base64.b64decode(encoded.group(1)).decode())


def test_start_job_records_what_it_launched(monkeypatch) -> None:
    """Without a manifest a running job is anonymous: a later launcher can see that a tmux
    session exists but not what it is, so it can neither adopt it nor safely replace it."""
    manifest = _captured_manifest(monkeypatch, "uv run scripts/train_value_function.py cfg --resume")
    assert manifest.command == "uv run scripts/train_value_function.py cfg --resume"
    assert manifest.working_dir == "/home/u/repo"
    assert manifest.tpu_name == "tpu-x"


def test_a_command_containing_quotes_survives_the_trip_to_the_pod(monkeypatch) -> None:
    """Training commands legitimately contain single quotes, which is why the manifest is
    base64'd rather than echoed. A plain echo would break out of its own shell quoting and
    write a truncated file -- and a truncated manifest raises on read, turning a normal
    launch into a hard failure."""
    tricky = "uv run scripts/train_value_function.py cfg --resume --note='a b' --filter=\"x'y\""
    assert _captured_manifest(monkeypatch, tricky).command == tricky


def test_the_manifest_is_written_before_the_job_starts(monkeypatch) -> None:
    """A job that outlives its launcher must already be identifiable, so the record cannot
    be written after the launch."""
    sent_commands: list[str] = []
    monkeypatch.setattr(_job.JobRunner, "_ssh", lambda self, cmd, **kwargs: _record_launch(sent_commands, cmd))
    _job.JobRunner("tpu-x", "zone-x", "project-x", "/home/u/repo").start_job("uv run scripts/train_value_function.py")
    manifest_write = next(i for i, cmd in enumerate(sent_commands) if "base64 -d" in cmd)
    launch = next(i for i, cmd in enumerate(sent_commands) if "tmux new-session" in cmd)
    assert manifest_write < launch


def test_observe_reports_an_unreachable_probe_as_unknown_not_idle(monkeypatch) -> None:
    """An unreachable pod must not be reported as having no job running: that is what would
    let a second trainer start on top of a live one."""
    runner = _job.JobRunner("tpu-x", "zone-x", "project-x", "/home/u/repo")
    monkeypatch.setattr(_job, "get_tpu_state", lambda *a, **k: "READY")
    monkeypatch.setattr(_job.JobRunner, "_probe_session", lambda self, *a, **k: "unknown")
    assert runner.observe().session_running is None


def test_observe_does_not_ssh_to_a_pod_that_is_not_ready(monkeypatch) -> None:
    """A pod that is gone or still creating has nothing to probe, and probing it would burn
    the full SSH retry budget to learn what the API already said."""
    runner = _job.JobRunner("tpu-x", "zone-x", "project-x", "/home/u/repo")
    monkeypatch.setattr(_job, "get_tpu_state", lambda *a, **k: _job.TPU_STATE_NOT_FOUND)
    monkeypatch.setattr(
        _job.JobRunner, "_probe_session", lambda self, *a, **k: pytest.fail("must not SSH to a non-READY pod")
    )
    observation = runner.observe()
    assert observation.tpu_state == _job.TPU_STATE_NOT_FOUND
    assert observation.session_running is None


def test_training_probe_detects_training_processes_but_never_a_launcher(monkeypatch) -> None:
    """On a supervisor pod, launchers run beside the jobs. A launcher's arguments, and those of the gcloud client
    carrying another launcher's job start, contain the training command. The gcloud client carrying this probe has
    the filter itself in its arguments."""
    job_start = _start_job_remote_command(monkeypatch, "uv run scripts/train_value_function.py cfg --resume")
    process_lines = "\n".join(
        [
            "101 python python scripts/train_value_function.py cfg --resume",
            "102 python3 /venv/bin/python3 scripts/produce_latent_bundles.py cfg --tpu-run",
            "103 pt_data_worker python -c from multiprocessing.spawn import spawn_main",
            "104 python /venv/bin/python scripts/run_on_tpu.py --user ada --command "
            "uv run scripts/train_value_function.py cfg --resume",
            "105 python /venv/bin/python scripts/run_on_tpu.py --command python scripts/produce_latent_bundles.py cfg",
            "106 bash bash -c python scripts/train_value_function.py cfg",
            "107 python python scripts/compute_norm_stats.py",
            _gcloud_ssh_client_process_line(108, _job._TRAIN_PROCESS_PROBE),
            _gcloud_ssh_client_process_line(109, job_start),
            "110 python3.12 python -m scripts.train_value_function cfg",
            "111 python3 python -m scripts.produce_latent_bundles cfg",
            "112 python3 python -m scripts.run_on_tpu --command python -m scripts.train_value_function cfg",
            "113 python3 python scripts/train_value_function_test.py",
            "114 pt_data_worker dataloader",
            "115 python3 python -c from multiprocessing.spawn import spawn_main",
            "116 python3 python -m scripts.release.train --package /work/Optimist cfg",
            "117 python3 python -m scripts.run_on_tpu --command python -m scripts.release.train cfg",
        ]
    )
    selected = subprocess.run(
        ["awk", _job._TRAIN_PROCESS_AWK_FILTER], input=process_lines, capture_output=True, text=True, check=True
    )
    assert selected.stdout.split() == ["101", "102", "103", "110", "111", "114", "115", "116"]


def test_mirror_sessions_use_a_tmux_server_of_their_pod(monkeypatch) -> None:
    """A shared server started by a launcher on a supervisor pod would hold the pod's own `job` session or other
    launchers' mirrors inside that launcher's memory-capped unit."""
    commands: list[list[str]] = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return CompletedProcess(args=command, returncode=0, stdout="tpu-v5e-ada-spot-16-0-123\n", stderr="")

    monkeypatch.setattr(_job.subprocess, "run", fake_run)
    runner = _job.JobRunner("v5e-ada-spot-16-0", "europe-west4-b", "project", "/nfs/work", None, num_workers=2)
    monkeypatch.setattr(runner, "_worker_mirror_ssh_commands", lambda remote_command: ["ssh a", "ssh b"])

    assert runner.create_local_tmux_session()
    runner.cleanup_local_tmux_session()
    assert _job.kill_local_tmux_sessions_for_tpu("v5e-ada-spot-16-0") == 1

    # Creating kills a leftover session, then adds one window per worker; cleanup kills it; the sweep lists and kills.
    assert len(commands) == 6
    assert all(tuple(command[:3]) == ("tmux", "-L", "tpu-mirrors-v5e-ada-spot-16-0") for command in commands)
    assert runner.local_attach_command.startswith("tmux -L tpu-mirrors-v5e-ada-spot-16-0 attach-session")
    assert _job.JobRunner("other-pod", "zone", "project", "/nfs/work").local_attach_command.startswith(
        "tmux -L tpu-mirrors-other-pod "
    )


@pytest.mark.parametrize(
    ("session", "listing", "ps_status", "workers"),
    [
        ("job", "", 0, 1),
        ("other", "123 python3 python -m scripts.train_value_function cfg", 0, 1),
        ("other", "", 1, 1),
        ("other", "", 0, 2),
    ],
)
def test_busy_or_unconfirmed_worker_refuses_launch_before_state_changes(
    monkeypatch, session, listing, ps_status, workers
):
    runner = _job.JobRunner("test-tpu", "zone", "project", "/remote", num_workers=workers)
    commands = []
    fake_worker = r"""
awk_path=$(command -v awk)
PATH=
hostname() { echo worker0; }
tmux() {
    if [[ "$1" != list-sessions ]]; then echo unexpected >&2; return 1; fi
    echo "\$1 $existing"
}
ps() { echo "$listing"; return "$ps_status"; }
awk() { "$awk_path" "$@"; }
"""

    def probe(command, **kwargs):
        assert not commands, "A failed preflight must leave the existing job untouched"
        commands.append(command)
        shell, flag, script, *args = shlex.split(command)
        return subprocess.run(
            [shell, flag, fake_worker + script, *args],
            env={"existing": session, "listing": listing, "ps_status": str(ps_status)},
            capture_output=True,
            text=True,
            check=False,
        )

    monkeypatch.setattr(runner, "_ssh", probe)
    with pytest.raises(RuntimeError, match="Could not confirm idle"):
        runner.start_job("echo unexpected")


@pytest.mark.parametrize(
    ("setup", "exit_code", "ps_status", "warning"),
    [
        (False, 0, 0, "Worker setup failed"),
        (True, 0, 0, "training processes still present"),
        (True, 7, 0, "training processes still present"),
        (True, 7, 1, "could not check"),
    ],
)
def test_worker_setup_gates_training_and_exit_probe_only_reports(
    tmp_path, monkeypatch, setup, exit_code, ps_status, warning
):
    workspace = tmp_path / "project"
    if setup:
        workspace.mkdir()
    state = tmp_path / ".cache/optimist_tpu_job/test-tpu"
    state.mkdir(parents=True)
    runner = _job.JobRunner("test-tpu", "zone", "project", str(workspace))
    commands = []
    monkeypatch.setattr(runner, "_ssh", lambda command, **kwargs: _record_launch(commands, command))
    runner.start_job(f"echo training-started; exit {exit_code}")
    launch = shlex.split(commands[-1])
    wrapper = launch[launch.index("-s") + 2]
    fake_worker = r"""
sleep() { :; }
hostname() { echo worker0; }
ps() { echo "99999999 python3 python scripts/produce_latent_bundles.py"; return "$ps_status"; }
xargs() { echo "unexpected xargs" >&2; return 1; }
kill() { echo "unexpected kill" >&2; return 1; }
"""
    result = subprocess.run(
        ["bash", "-c", fake_worker + wrapper],
        env={"HOME": str(tmp_path), "ps_status": str(ps_status)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "unexpected" not in result.stderr
    assert result.returncode == (exit_code if setup else 1), result.stderr
    assert int((state / "exit_code").read_text()) == result.returncode
    log = (state / "output.log").read_text()
    assert ("training-started" in log) == setup
    assert warning in log
