"""Job execution and monitoring for TPU jobs."""

import base64
from collections.abc import Mapping
import dataclasses
import datetime
import logging
import os
import re
import shlex
import socket
import subprocess
import time
from typing import Literal

from optimist.tpu.adopt import JobManifest
from optimist.tpu.gcloud import TPU_STATE_NOT_FOUND
from optimist.tpu.gcloud import TPU_STATE_UNKNOWN
from optimist.tpu.gcloud import direct_worker_ssh_commands
from optimist.tpu.gcloud import get_tpu_state
from optimist.tpu.gcloud import ssh_command
from optimist.tpu.manager import is_tpu_preempted
from optimist.tpu.slack import SlackNotifier

logger = logging.getLogger(__name__)

# "vanished" is a pod that the API reports as gone rather than preempted -- deleted out
# from under the run, by a collaborator or by a stray cleanup. It was previously
# indistinguishable from a healthy pod, because a failed describe and a missing one both
# arrived as None, so the monitor polled a nonexistent TPU forever.
JobState = Literal["completed", "failed", "preempted", "vanished"]
_ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")

# A session probe that could not reach the pod is its own answer. Folding it into
# "running" (the previous behaviour) keeps a network blip from being misread as a crash,
# but also means a launcher that has permanently lost SSH reports a healthy run forever.
SessionProbe = Literal["running", "stopped", "unknown"]

# Consecutive no-signal polls before the launcher escalates from a log line to a Slack
# alarm, and how often it repeats after that. At the default 30s poll that is ~5 minutes
# to the first alarm and ~10 between repeats: long enough that a transient blip stays
# quiet, short enough that a launcher blinded by expired credentials gets reported while
# the run it is supposed to be supervising is still alive.
_UNKNOWN_FIRST_ALARM_POLLS = 10
_UNKNOWN_REPEAT_ALARM_POLLS = 20


def should_alarm_on_unknown_streak(streak: int, *, first_alarm_at: int, repeat_every: int) -> bool:
    """Whether a run of consecutive no-signal polls should raise an alarm.

    Alarms once when the streak reaches ``first_alarm_at`` and then every
    ``repeat_every`` polls, so an outage lasting hours does not emit one alarm per poll.
    """
    if streak < first_alarm_at:
        return False
    return (streak - first_alarm_at) % repeat_every == 0


# Read-only check for launch conflicts and leftover workers. A supervisor and its SSH clients
# quote training commands in their own arguments. Their shells and the awk process are also visible.
_TRAIN_PROCESS_AWK_FILTER = (
    r'$2 == "pt_data_worker" { print $1; next } '
    r"$2 !~ /^python(3([.][0-9]+)?)?$/ { next } "
    r"/scripts[\/.]run_on_tpu([.]py)?([[:space:]]|$)/ || /tpu-vm ssh/ { next } "
    r"/multiprocessing[.]spawn/ || "
    r"/scripts[\/.](train_value_function|produce_latent_bundles|train_pytorch|release[\/.]train|train)"
    r"([.]py)?([[:space:]]|$)/ { print $1 }"
)
_TRAIN_PROCESS_PROBE = f"""ps -u "$UID" -o pid=,comm=,args= | awk '{_TRAIN_PROCESS_AWK_FILTER}'"""

# These snippets run on TPU workers without importing this package.
_WORKER_SESSION = (
    r"""
set -eo pipefail
export LC_ALL=C
session=$1
exit_file=$2
working_dir=$3
session_id() {
    local sessions name id
    if ! sessions=$(tmux list-sessions -F '#{session_id} #{session_name}' 2>&1); then
        case "$sessions" in
            "no server running on "*|"error connecting to "*" (No such file or directory)") return 0 ;;
            *) echo "$sessions" >&2; return 1 ;;
        esac
    fi
    while read -r id name; do
        if [[ ! "$id" =~ ^\$[0-9]+$ || -z "$name" ]]; then
            echo "Invalid tmux session listing" >&2
            return 1
        fi
        if [[ "$name" == "$session" ]]; then echo "$id"; fi
    done <<< "$sessions"
}
"""
    f"training_pids() {{ {_TRAIN_PROCESS_PROBE}; }}\n"
)

_CHECK_IDLE = r"""
id=$(session_id)
pids=$(training_pids)
if [[ -n "$id" || -n "$pids" ]]; then
    echo "Refusing to launch on $(hostname): existing session ID ${id:-none}, training PIDs ${pids:-none}" >&2
    exit 1
fi
echo "TPU_JOB_IDLE=$(hostname)"
"""

# Only an exact launcher session may be stopped. Matching process names never authorize a signal.
_STOP_WORKER = r"""
id=$(session_id)
if [[ -n "$id" ]]; then
    pane=$(tmux list-panes -s -t "$id" -F '#{session_windows}:#{window_panes}:#{pane_start_command}')
    if [[ "$pane" != 1:1:*"$exit_file"* || "$pane" != *"cd $working_dir && "* ]]; then
        echo "Refusing to stop an unrecognized tmux session on $(hostname)" >&2
        exit 1
    fi
    tmux kill-session -t "$id"
fi
for attempt in {1..10}; do
    id=$(session_id)
    pids=$(training_pids)
    if [[ -z "$id" && -z "$pids" ]]; then
        echo "TPU_JOB_STOPPED=$(hostname)"
        exit 0
    fi
    sleep 1
done
echo "Session or training processes remain on $(hostname); check the worker manually." >&2
exit 1
"""


# Keep enough per-worker output to include a deep Python traceback.
_OUTPUT_TAIL_LINES = 200
_SESSION_STATUS_SSH_TIMEOUT_SECONDS = 20
_PREEMPTION_CONFIRMATION_CHECKS = 3
_PREEMPTION_CONFIRMATION_INTERVAL_SECONDS = 5


def _build_run_and_capture_command(
    command: str,
    *,
    log_file: str,
    diagnostic_log_expr: str,
    exit_code_file: str,
) -> str:
    """Build a shell snippet that mirrors output and records the command's exit code.

    ``set -o pipefail`` is what keeps the recorded exit code honest: without it a
    user command that itself ends in a pipe (e.g. ``train.py | tee run.log``)
    makes the ``( ... )`` subshell report only the LAST stage's status — ``tee``'s
    0 — so a crashed job is misread as "completed successfully". With pipefail the
    ``( )`` subshell (which inherits the option) reports the failing head's status,
    and ``PIPESTATUS[0]`` reads that subshell — NOT the wrapper's own trailing
    ``tee`` — so the code written out is the user command's own exit.

    Requires bash for ``PIPESTATUS`` and ``pipefail``; the launcher runs the
    wrapper under the workers' default login shell, which is bash.

    Args:
        command: User command to execute.
        log_file: Per-worker local log path (the fast path for output reads).
        diagnostic_log_expr: Shell expression for the checkout-local diagnostic
            log path; receives the same tee'd stream.
        exit_code_file: Path the command's exit code is written to.
    """
    return (
        "set -o pipefail; "
        f"( {command} ) 2>&1 | tee {log_file} {diagnostic_log_expr}; "
        "job_exit_code=${PIPESTATUS[0]}; "
        # Report potential leftovers before the monitor can observe the exit code. A diagnostic
        # failure must not mask the training command's status.
        f"if ! remaining=$({_TRAIN_PROCESS_PROBE}); then "
        'echo "Warning: could not check for remaining training processes."; '
        'elif [[ -n "$remaining" ]]; then '
        'echo "Warning: training processes still present on $(hostname): $remaining"; '
        f"fi | tee -a {log_file} {diagnostic_log_expr}; "
        f"echo ${{job_exit_code}} > {exit_code_file}"
    )


def _local_mirror_tmux(tpu_name: str) -> tuple[str, ...]:
    """The tmux command for the server holding the local sessions that mirror ``tpu_name``'s workers.

    Each pod's mirrors get a server of their own, never the default one or another pod's (only launchers of the same
    pod share it). A tmux server stays in the systemd unit of the process that started it, and a launcher on a
    supervisor pod runs in a memory-capped unit: a shared server would put other sessions (other pods' launchers'
    mirrors, or a `job` session started on that host) under that launcher's cap and end them when its unit stops.
    """
    return ("tmux", "-L", f"tpu-mirrors-{tpu_name}")


def _local_tmux_session_prefix(tpu_name: str) -> str:
    """Common prefix for local tmux sessions mirroring a TPU's workers.

    `JobRunner.__init__` appends `{os.getpid()}` to make each launcher's
    session unique; matching the prefix recovers all of them regardless of
    which PID created which.
    """
    return f"tpu-{tpu_name}-"


def kill_local_tmux_sessions_for_tpu(tpu_name: str) -> int:
    """Kill every local tmux session mirroring this TPU's workers.

    Returns the number of sessions killed.
    """
    try:
        result = subprocess.run(
            [*_local_mirror_tmux(tpu_name), "ls", "-F", "#{session_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return 0
    if result.returncode != 0:
        return 0
    prefix = _local_tmux_session_prefix(tpu_name)
    sessions = [session_name for session_name in result.stdout.splitlines() if session_name.startswith(prefix)]
    for session in sessions:
        subprocess.run(
            [*_local_mirror_tmux(tpu_name), "kill-session", "-t", session],
            capture_output=True,
            check=False,
        )
    return len(sessions)


@dataclasses.dataclass(frozen=True)
class JobStatus:
    """Terminal result returned by :meth:`JobRunner.monitor_job`.

    ``exit_code`` is available when the remote wrapper recorded one.
    ``output_tail`` contains recent output collected from all workers.
    """

    state: JobState
    exit_code: int | None = None
    output_tail: str = ""


@dataclasses.dataclass(frozen=True)
class PodObservation:
    """Everything `decide_adoption` needs to know about a pod, gathered in one pass.

    Kept separate from the decision so the gathering can fail partially -- an unreachable
    pod still yields an observation, with the parts it could not read left as None -- and
    so the decision itself stays testable without a TPU.
    """

    tpu_state: str
    session_running: bool | None
    """None when the probe could not reach the pod, which is NOT "nothing is running"."""
    manifest: JobManifest | None


class JobRunner:
    """Runs and monitors jobs on TPU via tmux."""

    def __init__(
        self,
        tpu_name: str,
        zone: str,
        project: str,
        working_dir: str,
        notifier: SlackNotifier | None = None,
        num_workers: int = 1,
        ssh_user: str | None = None,
    ):
        """Initialize the job runner.

        Args:
            tpu_name: TPU VM name
            zone: GCP zone
            project: GCP project ID
            working_dir: Working directory on TPU
            notifier: Optional Slack notifier
            num_workers: Number of TPU workers (hosts)
            ssh_user: Remote Linux user. ``None`` uses gcloud's default.
        """
        self.tpu_name = tpu_name
        self.zone = zone
        self.project = project
        self.working_dir = working_dir
        self.notifier = notifier
        self.num_workers = num_workers
        self.ssh_user = ssh_user
        self._state_dir = f"$HOME/.cache/optimist_tpu_job/{tpu_name}"
        self._exit_code_file = f"{self._state_dir}/exit_code"
        self._log_file = f"{self._state_dir}/output.log"
        self._launch_marker_file = f"{self._state_dir}/launch_started"
        self._manifest_file = f"{self._state_dir}/manifest.json"
        self._diagnostic_log_dir = f"{working_dir.rstrip('/')}/.tpu_job_logs/{tpu_name}"
        # The launcher reads each marker's zone to probe for jobs before modifying the shared venv.
        self._active_job_marker = f"{working_dir.rstrip('/')}/.tpu_active_jobs/{tpu_name}"
        # The PID keeps local mirrors from concurrent launchers distinct.
        self._local_session_name = f"{_local_tmux_session_prefix(tpu_name)}{os.getpid()}"
        self._local_mirror_tmux = _local_mirror_tmux(tpu_name)
        # Set by `start_job`, so an alarm raised mid-monitor can name the run it concerns.
        # Also set when adopting, from the manifest the earlier launcher left behind.
        self._command = ""

    def _ssh(
        self,
        command: str,
        *,
        worker: str = "all",
        check: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """SSH a command to this TPU as the configured user (see gcloud.ssh_command)."""
        return ssh_command(
            self.tpu_name,
            self.zone,
            command,
            project=self.project,
            worker=worker,
            check=check,
            timeout=timeout,
            ssh_user=self.ssh_user,
        )

    def share_compilation_cache(self, cache_dir: str) -> None:
        """Open the compilation cache directory to every user and check that this pod's user can write to it.

        Pods map users to different uids, so a cache directory one pod created can be read-only for the next, and JAX
        then silently recompiles every program on every run. The directory is made world-writable and its existing
        entries world-readable, so any pod reuses them; the write probe fails the launch instead of the first compile.
        Every worker runs this at once, so other workers' `.write_probe_*` files appear and vanish while each `find`
        runs. `! -name` rejects them before any test that stats them, so `chmod` never gets one, and
        `-ignore_readdir_race` keeps `find` from failing on an entry that vanished between being listed and a stat
        `find` may make anyway (on NFS).
        """
        quoted_cache_dir = shlex.quote(cache_dir)
        steps = (
            f"sudo mkdir -p {quoted_cache_dir}",
            f"sudo chmod 0777 {quoted_cache_dir}",
            f"sudo find {quoted_cache_dir} -ignore_readdir_race -maxdepth 1 ! -name '.write_probe_*' -type f "
            "! -perm -a+r -exec chmod a+r {} +",
            f"probe={quoted_cache_dir}/.write_probe_$(hostname)_$$",
            "touch $probe",
            "rm $probe",
        )
        self._ssh(" && ".join(steps), worker="all")

    def start_job(
        self,
        command: str,
        session_name: str = "job",
        *,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        """Start a job in a tmux session.

        Args:
            command: Command to run
            session_name: tmux session name
            environment: Environment variables exported before running the command
        """
        logger.info("Starting job on TPU %s: %s", self.tpu_name, command)
        self._command = command

        environment = environment or {}
        invalid_names = [name for name in environment if _ENVIRONMENT_VARIABLE_NAME.fullmatch(name) is None]
        if invalid_names:
            raise ValueError(f"Invalid environment variable name(s): {invalid_names}")
        environment_exports = "".join(
            f"export {name}={shlex.quote(value)} && " for name, value in sorted(environment.items())
        )

        # Probe the entire pod before touching any worker's existing manifest, logs or launch marker.
        self._check_workers(session_name, script=_CHECK_IDLE, marker="TPU_JOB_IDLE", action="idle")
        self._ssh(
            f"mkdir -p {self._state_dir} && "
            f"rm -f {self._exit_code_file} {self._log_file} {self._launch_marker_file} {self._manifest_file} "
            f"{self._diagnostic_log_dir}/$(hostname).log",
            worker="all",
        )
        self._write_manifest(command)

        # Ensure uv is in PATH (installed to ~/.local/bin by default).
        # The checkout-local copy preserves diagnostics beyond the tmux session.
        # On local-disk deployments each worker retains its own hostname log.
        run_and_capture = _build_run_and_capture_command(
            command,
            log_file=self._log_file,
            diagnostic_log_expr='"$diagnostic_log"',
            exit_code_file=self._exit_code_file,
        )
        full_command = (
            f'export PATH="$HOME/.local/bin:$PATH" && '
            f"{environment_exports}"
            # No OpenTelemetry collector runs on TPU workers.
            f"export OTEL_SDK_DISABLED=true && "
            # stdout is piped through tee, so force Python to flush diagnostics.
            f"export PYTHONUNBUFFERED=1 && "
            # A bare `uv run` in the user command implicitly syncs the venv to the
            # DEFAULT dependency set, pruning the extras the installer put there
            # (`uv sync --extra tpu --extra maxdiffusion --extra rlds`, see
            # code_sync.install_deps). Measured casualties: nvidia-npp-cu12 dropped, so
            # torchcodec died at batch 0 with `RuntimeError: libnppicc.so.12`; libtpu
            # dropped, so the run silently fell back to CPU. On top of that all 8 workers
            # re-synced the ONE shared-NFS venv concurrently and raced it (SIGPIPE, exit
            # 141). Set the env var rather than appending `--no-sync` to the command so it
            # also covers any nested `uv run` the job spawns. The venv is updated
            # deliberately via install_deps / --install-deps, so losing the implicit
            # repair means a stale venv fails fast instead of degrading the run.
            f"export UV_NO_SYNC=1 && "
            # torchcodec's CUDA build links `libnppicc.so.12`, which ships in
            # `nvidia-npp-cu12`. That wheel's libraries carry only a `$ORIGIN` RUNPATH
            # (enough to find their own siblings, nothing that makes them findable) and
            # torch does not preload NPP, so the dynamic loader never resolves them out
            # of the venv's `nvidia/npp/lib` even when the package IS installed. The
            # interpreter version is globbed on the worker rather than hardcoded because
            # the venv's python is whatever the installer picked. With nullglob off a
            # glob that matches nothing stays literal, so it is the `[ -d ]` guard -- not
            # an empty expansion -- that keeps an unexpanded pattern off the loader path
            # and leaves the `&&` chain at 0. That skip is deliberately NOT the fail-fast
            # boundary: a job that actually needs NPP raises loudly at the torchcodec
            # import, while jobs that never decode video must not be blocked on an
            # absent optional dependency.
            f"for npp_lib_dir in {self.working_dir.rstrip('/')}/.venv/lib/python3.*/site-packages/nvidia/npp/lib; do "
            'if [ -d "$npp_lib_dir" ]; then '
            'export LD_LIBRARY_PATH="$npp_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi; '
            "done && "
            # Use a per-job libtpu log directory owned by the SSH user.
            f'export TPU_LOG_DIR="$HOME/.cache/tpu_logs/$(date +%s)_$$" && '
            f'mkdir -p "$TPU_LOG_DIR" && '
            f"cd {self.working_dir} && "
            f"mkdir -p {self._diagnostic_log_dir} && "
            f"diagnostic_log={self._diagnostic_log_dir}/$(hostname).log && "
            f"mkdir -p $(dirname {self._active_job_marker}) && "
            f"echo {self.zone} > {self._active_job_marker} || {{ "
            "setup_status=$?; "
            f'echo "Worker setup failed (exit $setup_status)." | tee -a {self._log_file}; '
            f'echo "$setup_status" > {self._exit_code_file}; exit "$setup_status"; }}; '
            f"{run_and_capture}; "
            f"rm -f {self._active_job_marker}; "
            f"if [ ${{job_exit_code}} -ne 0 ]; then "
            f"echo 'Job failed (exit ${{job_exit_code}}); keeping tmux session alive for 30s.' "
            f'| tee -a {self._log_file} "$diagnostic_log"; '
            f"sleep 30; "
            f"fi; "
            f"exit ${{job_exit_code}}"
        )

        escaped_command = full_command.replace("'", "'\\''")
        # A worker=all SSH batch can partially succeed before gcloud returns an error.
        # Persist launch success outside tmux so retrying the batch cannot start a
        # short-lived command twice on workers reached by the first attempt.
        tmux_cmd = (
            f"if [ ! -e {self._launch_marker_file} ]; then "
            f"tmux new-session -d -s {session_name} '{escaped_command}' && "
            f"touch {self._launch_marker_file}; "
            "fi"
        )

        self._ssh(tmux_cmd, worker="all")

        logger.info("Job started in tmux session '%s'", session_name)

    def kill_job(self, session_name: str = "job") -> None:
        """Stop only this launcher's tmux session."""
        logger.info("Stopping tmux session %r on TPU %s...", session_name, self.tpu_name)
        self._check_workers(session_name, script=_STOP_WORKER, marker="TPU_JOB_STOPPED", action="stop")

    def _check_workers(self, session_name: str, *, script: str, marker: str, action: str) -> None:
        """Require a clean report from every distinct host."""
        if not re.fullmatch(r"[A-Za-z0-9_-]+", session_name):
            raise ValueError(f"Invalid tmux session name: {session_name!r}")
        command = shlex.join(
            [
                "bash",
                "-c",
                _WORKER_SESSION + script,
                action,
                session_name,
                self._exit_code_file,
                self.working_dir,
            ]
        )
        # Checked all-worker SSH automatically repeats the entire command on failure. Never replay a stop.
        result = self._ssh(command, worker="all", check=False, timeout=90)
        workers = re.findall(rf"(?m)\b{marker}=([a-zA-Z0-9_.-]+)$", result.stdout)
        if result.returncode or len(workers) != self.num_workers or len(set(workers)) != self.num_workers:
            raise RuntimeError(
                f"Could not confirm {action} on {self.tpu_name}: SSH exit {result.returncode}, "
                f"confirmed {len(set(workers))}/{self.num_workers} workers. {result.stderr.strip()}"
            )

    def monitor_job(
        self,
        session_name: str = "job",
        poll_interval: float = 30,
    ) -> JobStatus:
        """Monitor a running job until completion, failure, preemption, or vanishing.

        Args:
            session_name: tmux session name
            poll_interval: Time between status checks in seconds

        Returns:
            Final job status
        """
        logger.info("Monitoring job in session '%s'", session_name)
        unknown_streak = 0

        while True:
            tpu_state = get_tpu_state(self.tpu_name, self.zone, self.project)

            if tpu_state == TPU_STATE_NOT_FOUND:
                logger.warning("TPU %s no longer exists", self.tpu_name)
                return JobStatus(state="vanished")

            # Neither alive nor confirmed dead. Report it and keep polling: recreating or
            # declaring failure here would act on an answer we do not have.
            if tpu_state == TPU_STATE_UNKNOWN:
                unknown_streak += 1
                self._report_blind_poll(unknown_streak, reason="the TPU state could not be read")
                time.sleep(poll_interval)
                continue

            if self._confirm_preemption():
                if self._session_is_confirmed_running(session_name):
                    logger.warning(
                        "Ignoring contradictory preemption state for TPU %s because every worker still "
                        "reports the live job session",
                        self.tpu_name,
                    )
                else:
                    logger.warning("TPU %s was preempted", self.tpu_name)
                    return JobStatus(state="preempted")

            exit_code = self._get_exit_code()
            if exit_code is None:
                session_probe = self._probe_session(session_name)
                if session_probe == "unknown":
                    unknown_streak += 1
                    self._report_blind_poll(unknown_streak, reason="the job session could not be probed")
                    time.sleep(poll_interval)
                    continue
                if session_probe == "stopped":
                    exit_code = self._wait_for_exit_code()
                    if exit_code is None:
                        output_tail = self.get_output(session_name)
                        if self._wait_for_preemption_state():
                            logger.warning("TPU %s was preempted (detected after session loss)", self.tpu_name)
                            return JobStatus(state="preempted", output_tail=output_tail)
                        if get_tpu_state(self.tpu_name, self.zone, self.project) == TPU_STATE_NOT_FOUND:
                            logger.warning("TPU %s no longer exists (detected after session loss)", self.tpu_name)
                            return JobStatus(state="vanished", output_tail=output_tail)
                        logger.warning("Job stopped without complete exit-code records")
                        return JobStatus(state="failed", output_tail=output_tail)

            unknown_streak = 0

            if exit_code is not None:
                output_tail = self.get_output(session_name)
                if exit_code == 0:
                    logger.info("Job completed successfully")
                    return JobStatus(state="completed", exit_code=exit_code, output_tail=output_tail)
                logger.warning("Job failed with exit code %s", exit_code)
                return JobStatus(state="failed", exit_code=exit_code, output_tail=output_tail)

            time.sleep(poll_interval)

    def _report_blind_poll(self, streak: int, *, reason: str) -> None:
        """Log a poll that produced no usable signal, escalating on a sustained streak.

        A blind launcher looks exactly like a healthy one from the outside, which is the
        whole failure being addressed here, so a streak is never allowed to pass quietly.
        No action is taken on it either -- the alarm exists precisely because the right
        action is unknowable from here.
        """
        logger.warning(
            "No usable signal for TPU %s (%s); consecutive blind polls: %d",
            self.tpu_name,
            reason,
            streak,
        )
        if self.notifier is not None and should_alarm_on_unknown_streak(
            streak,
            first_alarm_at=_UNKNOWN_FIRST_ALARM_POLLS,
            repeat_every=_UNKNOWN_REPEAT_ALARM_POLLS,
        ):
            self.notifier.notify_error(
                self.tpu_name,
                f"Supervision has been blind for {streak} consecutive polls ({reason}). No action taken: "
                "the run may be alive, dead or preempted. Check gcloud credentials and connectivity.",
                self._command,
            )

    def _wait_for_exit_code(self, max_wait: float = 60, poll_interval: float = 5) -> int | None:
        """Retry incomplete all-worker exit-code probes for a bounded interval."""
        deadline = time.time() + max_wait
        while True:
            exit_code = self._get_exit_code()
            if exit_code is not None:
                return exit_code
            if time.time() >= deadline:
                return None
            time.sleep(poll_interval)

    def _confirm_preemption(
        self,
        *,
        checks: int = _PREEMPTION_CONFIRMATION_CHECKS,
        poll_interval: float = _PREEMPTION_CONFIRMATION_INTERVAL_SECONDS,
    ) -> bool:
        """Require consecutive preemption observations before detaching from a live job."""
        if checks <= 0:
            raise ValueError("checks must be positive.")
        for attempt in range(checks):
            if not is_tpu_preempted(self.tpu_name, self.zone, self.project):
                return False
            if attempt < checks - 1:
                time.sleep(poll_interval)
        return True

    def _session_is_confirmed_running(self, session_name: str) -> bool:
        """Return true only with positive live-session evidence from every worker."""
        try:
            result = self._ssh(
                f"tmux has-session -t {session_name} 2>/dev/null && echo TPU_JOB_SESSION_RUNNING",
                worker="all",
                check=False,
                timeout=_SESSION_STATUS_SSH_TIMEOUT_SECONDS,
            )
        except Exception:
            return False
        return result.returncode == 0 and result.stdout.count("TPU_JOB_SESSION_RUNNING") == self.num_workers

    def _wait_for_preemption_state(self, max_wait: float = 60, poll_interval: float = 5) -> bool:
        """Re-poll TPU state to disambiguate session-loss from preemption.

        GCP preemption stops SSH immediately but the TPU's API state can lag
        a few seconds before flipping to PREEMPTED. Retry briefly so a
        preempted run isn't misclassified as a crash with exit_code=None.
        """
        deadline = time.time() + max_wait
        consecutive_observations = 0
        while time.time() < deadline:
            if is_tpu_preempted(self.tpu_name, self.zone, self.project):
                consecutive_observations += 1
                if consecutive_observations == _PREEMPTION_CONFIRMATION_CHECKS:
                    return True
            else:
                consecutive_observations = 0
            time.sleep(poll_interval)
        return False

    def _write_manifest(self, command: str) -> None:
        """Record what this launcher is starting, so a later one can recognize it.

        Base64 is used to carry the JSON through SSH because a training command may
        legitimately contain single quotes, which would break out of the shell quoting
        that a plain echo needs. Written to every worker: worker 0 is what gets read
        back, but a manifest present only there would make a pod look unidentifiable
        from any other host.
        """
        manifest = JobManifest(
            tpu_name=self.tpu_name,
            working_dir=self.working_dir,
            command=command,
            launcher_host=socket.gethostname(),
            started_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        )
        encoded_manifest = base64.b64encode(manifest.to_json().encode()).decode()
        self._ssh(f"printf '%s' '{encoded_manifest}' | base64 -d > {self._manifest_file}", worker="all")

    def read_manifest(self) -> JobManifest | None:
        """Read back the job identity recorded on the pod, or None if there isn't one.

        An unreadable pod and a pod with no manifest both yield None. That is safe here
        only because the caller pairs this with the session probe, which reports its own
        unreachability separately -- a pod that cannot be reached refuses before the
        manifest is ever consulted.
        """
        try:
            ssh_result = self._ssh(f"cat {self._manifest_file} 2>/dev/null || echo ''", worker="0", check=False)
        except Exception as error:
            logger.warning("Could not read the job manifest on %s: %s", self.tpu_name, error)
            return None
        return JobManifest.from_ssh_output(ssh_result.stdout)

    def observe(self, session_name: str = "job") -> PodObservation:
        """Gather the pod's state, job liveness, and job identity in one pass."""
        tpu_state = get_tpu_state(self.tpu_name, self.zone, self.project)
        if tpu_state != "READY":
            # Nothing else is meaningful -- and on a pod that is gone or still creating,
            # the SSH probe would burn its full retry budget to say so.
            return PodObservation(tpu_state=tpu_state, session_running=None, manifest=None)
        session_probe = self._probe_session(session_name)
        session_running = None if session_probe == "unknown" else session_probe == "running"
        manifest = self.read_manifest() if session_running else None
        return PodObservation(tpu_state=tpu_state, session_running=session_running, manifest=manifest)

    def adopt_running_job(self, manifest: JobManifest) -> None:
        """Take over monitoring of a job this launcher did not start.

        Only the command is carried over, so alarms raised during the adopted run name
        what is actually running rather than what this invocation was told to run.
        """
        self._command = manifest.command
        logger.info(
            "Adopting job on TPU %s (started %s from %s): %s",
            self.tpu_name,
            manifest.started_at,
            manifest.launcher_host,
            manifest.command,
        )

    def _probe_session(self, session_name: str, *, ssh_retries: int = 3) -> SessionProbe:
        """Check whether the tmux session is running, across every worker.

        Retries transient SSH failures before giving up.

        Args:
            session_name: tmux session name
            ssh_retries: number of SSH retries before giving up

        Returns:
            "running" if at least one worker reports the session running, "stopped" if
            every worker reports it stopped, or "unknown" when no attempt produced a
            complete answer from every worker. Returning "unknown" rather than defaulting
            to "running" -- the previous behaviour -- matters because a launcher that has
            permanently lost SSH must not report a healthy run indefinitely; callers alarm
            on "unknown" and take no action on it.
        """
        for attempt in range(ssh_retries):
            try:
                result = self._ssh(
                    f"tmux has-session -t {session_name} 2>/dev/null "
                    "&& echo TPU_JOB_SESSION_RUNNING || echo TPU_JOB_SESSION_STOPPED",
                    worker="all",
                    check=False,
                    timeout=_SESSION_STATUS_SSH_TIMEOUT_SECONDS,
                )
                stopped_count = result.stdout.count("TPU_JOB_SESSION_STOPPED")
                running_count = result.stdout.count("TPU_JOB_SESSION_RUNNING")
                if result.returncode == 0 and running_count + stopped_count == self.num_workers:
                    if stopped_count:
                        logger.info("Job session stopped on %d/%d TPU workers", stopped_count, self.num_workers)
                    return "running" if running_count > 0 else "stopped"
                logger.warning(
                    "Incomplete all-worker session probe: returncode=%d running=%d stopped=%d expected=%d",
                    result.returncode,
                    running_count,
                    stopped_count,
                    self.num_workers,
                )
            except Exception as error:
                logger.warning(
                    "_probe_session SSH attempt %d/%d failed: %s",
                    attempt + 1,
                    ssh_retries,
                    error,
                )
            if attempt < ssh_retries - 1:
                time.sleep(5)
        # Couldn't get a clear signal from any retry. Report it as such rather than
        # guessing -- a launcher that has permanently lost SSH must not report a healthy
        # run forever, which is what returning "running" here used to do.
        logger.warning("_probe_session: %d retries exhausted, session state unknown", ssh_retries)
        return "unknown"

    def _get_exit_code(self) -> int | None:
        """Aggregate recorded worker exit codes.

        Returns the first nonzero code, zero only when every worker reports
        zero, and ``None`` when no failure is recorded but results are missing.
        """
        result = self._ssh(
            f"exit_code=$(cat {self._exit_code_file} 2>/dev/null || true); "
            'echo "TPU_JOB_EXIT_CODE=${exit_code:-missing}"',
            worker="all",
            check=False,
        )
        exit_codes: list[int] = []
        for line in result.stdout.splitlines():
            _, separator, value = line.partition("TPU_JOB_EXIT_CODE=")
            if not separator or value == "missing":
                continue
            try:
                exit_codes.append(int(value))
            except ValueError:
                continue
        nonzero_exit_codes = [exit_code for exit_code in exit_codes if exit_code != 0]
        if nonzero_exit_codes:
            return nonzero_exit_codes[0]
        if len(exit_codes) == self.num_workers:
            return 0
        return None

    def get_output(self, session_name: str = "job", lines: int = _OUTPUT_TAIL_LINES) -> str:
        """Get recent output from the job.

        Reads every worker's local log, falling back to their tmux panes.

        Args:
            session_name: tmux session name
            lines: Number of trailing lines to capture

        Returns:
            Recent output as string
        """
        # Try to read from persistent log file first
        result = self._ssh(
            f"tail -n {lines} {self._log_file} 2>/dev/null || echo ''",
            worker="all",
            check=False,
        )
        if result.stdout.strip():
            return result.stdout

        # Fall back to tmux capture if log file not available
        result = self._ssh(
            f"tmux capture-pane -t {session_name} -p -S -{lines} 2>/dev/null || echo ''",
            worker="all",
            check=False,
        )
        return result.stdout

    def _worker_mirror_ssh_commands(self, remote_command: str) -> list[str]:
        """Build the per-worker SSH command lines backing the local mirror windows.

        Prefers direct ssh. The gcloud fallback leaves a Cloud SDK Python
        process resident per worker for the life of the attach, which on a
        large pod costs more memory than the ssh connections themselves.

        Args:
            remote_command: Command to run on each worker

        Returns:
            Shell command strings indexed by worker
        """
        direct_commands = direct_worker_ssh_commands(
            self.tpu_name,
            self.zone,
            self.project,
            remote_command,
            num_workers=self.num_workers,
            ssh_user=self.ssh_user,
        )
        if direct_commands is not None:
            return direct_commands

        logger.info("Could not resolve worker IPs; mirroring %s through gcloud SSH", self.tpu_name)
        ssh_target = f"{self.ssh_user}@{self.tpu_name}" if self.ssh_user else self.tpu_name
        gcloud_ssh_base = f"gcloud compute tpus tpu-vm ssh {ssh_target} --zone={self.zone} --project={self.project}"
        return [f"{gcloud_ssh_base} --worker={worker} -- {remote_command}" for worker in range(self.num_workers)]

    def create_local_tmux_session(self, remote_session_name: str = "job") -> bool:
        """Create a local tmux session with one window per worker for viewing outputs.

        Each window SSHs into a TPU worker and attaches to the remote tmux session.

        Args:
            remote_session_name: Name of the remote tmux session to attach to

        Returns:
            True if session was created successfully
        """
        self.cleanup_local_tmux_session()

        ssh_commands = self._worker_mirror_ssh_commands(f"tmux attach-session -t {remote_session_name}")

        try:
            for worker, ssh_cmd in enumerate(ssh_commands):
                add_window = ["new-session", "-d", "-s"] if worker == 0 else ["new-window", "-t"]
                subprocess.run(
                    [
                        *self._local_mirror_tmux,
                        *add_window,
                        self._local_session_name,
                        "-n",
                        f"worker-{worker}",
                        ssh_cmd,
                    ],
                    check=True,
                )

            logger.info(
                "Created local tmux session '%s' with %d worker windows",
                self._local_session_name,
                self.num_workers,
            )
            return True

        except (subprocess.CalledProcessError, FileNotFoundError) as error:
            # FileNotFoundError is tmux itself being absent from the LAUNCHER. The mirror
            # is a convenience for watching workers; supervision does not depend on it, so
            # losing it must not take down the process that is watching for a preemption.
            logger.warning("Failed to create local tmux session: %s", error)
            return False

    def cleanup_local_tmux_session(self) -> None:
        """Clean up the local tmux session if it exists.

        `check=False` covers a failing tmux, not a missing one: without the binary,
        subprocess raises before there is any exit status to ignore. This runs from a
        `finally:`, where that exception would replace whatever the run was actually
        returning.
        """
        try:
            subprocess.run(
                [*self._local_mirror_tmux, "kill-session", "-t", self._local_session_name],
                capture_output=True,
                check=False,
            )
        except FileNotFoundError:
            logger.debug("tmux is not installed locally; no mirror session to clean up")

    @property
    def local_attach_command(self) -> str:
        """Shell command that attaches to the local tmux session mirroring this pod's workers."""
        return shlex.join([*self._local_mirror_tmux, "attach-session", "-t", self._local_session_name])
