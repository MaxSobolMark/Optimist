"""Deciding what to do about a job already running on a pod.

A TPU job runs in a detached tmux session, so it outlives the launcher that started
it: killing the launcher (closed laptop, dropped SSH, expired credentials) leaves a
healthy job running with nothing watching it. Recovering from that means relaunching,
and relaunching used to be destructive -- `start_job` killed any existing session before
starting -- so the natural way to regain monitoring destroyed the very run it was
reaching for.

This module holds the decision that fixes it, kept free of I/O so the table below can be
tested without provisioning anything. The caller supplies what it observed on the pod;
this returns one of three actions and the reason it chose it.

Identity is `(working_dir, normalized command)`. Not a parsed config or exp-name: pulling
those out of an arbitrary training command means reimplementing the training CLI's
parser and re-breaking every time a flag moves. The full command string is stable across
a relaunch precisely because the adopt flags live on the launcher, not in it. The cost is
that editing the training command makes adoption refuse rather than attach, which is the
safe direction -- a different command is a different job.
"""

import dataclasses
import json
from typing import Literal

# "monitor": a job matching this launch is already running; attach to it and watch.
# "start":   nothing is running here; launch normally.
# "refuse":  the pod could not be shown safe to act on, and acting would risk killing a
#            running job or reporting a job that is not ours as if it were.
AdoptionAction = Literal["monitor", "start", "refuse"]


def normalize_command(command: str) -> str:
    """Collapse a command to the form used for identity comparison.

    Only whitespace is normalized. Anything cleverer (sorting flags, dropping ones judged
    irrelevant) would decide on the user's behalf that two different commands are the
    same job, which is the one mistake this comparison exists to prevent.
    """
    return " ".join(command.split())


@dataclasses.dataclass(frozen=True)
class JobManifest:
    """What `start_job` records about the job it launched, so a later launcher can
    recognize it rather than guess from a bare tmux session name."""

    tpu_name: str
    working_dir: str
    command: str
    launcher_host: str
    started_at: str

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "JobManifest | None":
        """Parse a manifest read off a pod.

        Returns None for an ABSENT manifest -- an empty read is the expected answer for a
        job started before manifests existed, or by another tool, and the caller handles
        it as "a job I cannot identify" rather than as a failure.

        Malformed content is a different thing and raises: a file that exists but does not
        parse means something wrote garbage where the job's identity should be, and
        treating that as "no manifest" would quietly downgrade a corrupted pod to a
        recoverable one.
        """
        if not text.strip():
            return None
        payload = json.loads(text)
        required_field_names = {field.name for field in dataclasses.fields(cls)}
        missing_field_names = required_field_names - payload.keys()
        if missing_field_names:
            raise ValueError(f"Job manifest is missing required field(s): {sorted(missing_field_names)}")
        return cls(**{field_name: payload[field_name] for field_name in required_field_names})

    @classmethod
    def from_ssh_output(cls, text: str) -> "JobManifest | None":
        """Parse a manifest out of raw SSH stdout, which carries more than the file.

        gcloud interleaves its own output with the remote command's -- host-key notices,
        deprecation warnings, per-worker prefixes -- so the file arrives surrounded by
        lines that are not JSON. Handing that straight to a strict parser would make any
        one banner line look like a corrupt manifest and raise out of a launch.

        `to_json` emits a single line, so a line that both opens and closes an object is
        the manifest; the last such line wins, since banners precede the output. This
        keeps transport noise separate from corruption WITHOUT softening the corruption
        check: a line that starts an object and never finishes it, or one that parses but
        lacks fields, still raises.
        """
        for line in reversed(text.splitlines()):
            candidate_line = line.strip()
            if candidate_line.startswith("{") and candidate_line.endswith("}"):
                return cls.from_json(candidate_line)
        # A brace ANYWHERE would let unrelated output be reported as a corrupt manifest.
        # Only a line that opens an object where the file's own content would start is
        # evidence that a manifest was written and did not survive.
        if any(line.strip().startswith("{") for line in text.splitlines()):
            raise ValueError(
                "The pod holds something at the job manifest path, but no complete JSON object could be read "
                f"from it: {text.strip()[:200]!r}"
            )
        return None

    def describes(self, *, working_dir: str, command: str) -> bool:
        """Whether this manifest describes the job the caller is asking to run."""
        return self.working_dir == working_dir and normalize_command(self.command) == normalize_command(command)


@dataclasses.dataclass(frozen=True)
class AdoptionDecision:
    action: AdoptionAction
    reason: str
    """Why this action was chosen, phrased for a human reading a log line or a Slack
    alarm. Every refusal carries one, since a refusal the operator cannot act on is
    barely better than a crash."""


def decide_adoption(
    *,
    tpu_state: str,
    owner_is_ours: bool | None,
    session_running: bool | None,
    manifest: JobManifest | None,
    working_dir: str,
    command: str,
    adopt: bool = False,
    restart_existing: bool = False,
    allow_foreign_pod: bool = False,
) -> AdoptionDecision:
    """Choose between attaching to a running job, starting one, and refusing.

    Args:
        tpu_state: Three-way state from `gcloud.get_tpu_state`; only "READY" proceeds.
        owner_is_ours: Whether the pod name parses to our owner. None means the name
            could not be parsed, which is the same absence of proof as a foreign owner.
        session_running: Whether a job session is alive on the pod. None means the probe
            could not reach the pod, which is not "nothing is running".
        manifest: The job's recorded identity, or None if it could not be read.
        working_dir: Working dir this launch would use.
        command: Command this launch would run.
        adopt: Attach to a matching running job instead of starting one. With no match
            this refuses rather than starting, so a mistyped adopt never silently
            becomes a fresh run.
        restart_existing: Request a fresh launch after a verified stop of the matching launcher session.
        allow_foreign_pod: Proceed on a pod whose name says it belongs to someone else.
    """
    if tpu_state != "READY":
        return AdoptionDecision(
            "refuse",
            f"The pod is not READY (state: {tpu_state}), so nothing can be started on it or adopted from it.",
        )

    if not owner_is_ours and not allow_foreign_pod:
        owner_description = (
            "another owner" if owner_is_ours is False else "an owner that could not be parsed from the name"
        )
        return AdoptionDecision(
            "refuse",
            f"The pod belongs to {owner_description}. Starting a job on it would consume capacity in their namespace, and "
            "adopting one would report their run as ours. Pass --allow-foreign-pod only if they cleared it.",
        )

    # An unreachable probe is the dangerous case: it looks exactly like an idle pod, and
    # treating it as one starts a second training job on top of a running one -- both
    # processes then compete for the same TPU chips and the same checkpoint directory.
    if session_running is None:
        return AdoptionDecision(
            "refuse",
            "Could not reach the pod to see whether a job is already running on it. Starting one now could "
            "put a second job on top of a live one; check SSH and credentials, then retry.",
        )

    if restart_existing:
        return AdoptionDecision(
            "start",
            "Restart requested. Each worker must confirm the matching launcher session has stopped.",
        )

    if not session_running:
        if adopt:
            return AdoptionDecision(
                "refuse",
                "--adopt was requested but no job is running on the pod. Relaunch without --adopt to start one.",
            )
        return AdoptionDecision("start", "No job is running on the pod.")

    if manifest is None:
        return AdoptionDecision(
            "refuse",
            "A job is running on the pod but did not record what it is, so it cannot be shown to be this launch. "
            "Adopting it could report unrelated output as this run's. Inspect "
            "the pod, then pass --restart-existing if it really should be replaced.",
        )

    if not manifest.describes(working_dir=working_dir, command=command):
        return AdoptionDecision(
            "refuse",
            f"A different job is already running on the pod (working_dir {manifest.working_dir!r}, started "
            f"{manifest.started_at} from {manifest.launcher_host}). Pass "
            "--restart-existing only to replace a matching launcher session in the same working directory.",
        )

    return AdoptionDecision(
        "monitor",
        f"This job is already running on the pod (started {manifest.started_at} from {manifest.launcher_host}); "
        "attaching to it instead of starting a second copy.",
    )
