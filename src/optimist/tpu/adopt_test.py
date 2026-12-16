"""Tests for the adoption decision table and the job manifest.

Every case here is reachable from a real recovery: a launcher killed mid-run, a pod
someone else is using, a job started before manifests existed. The table is pure, so all
of it is checked without provisioning a TPU.
"""

import json

import pytest

from optimist.tpu.adopt import JobManifest
from optimist.tpu.adopt import decide_adoption

_WORKING_DIR = "/home/alice/batch_value_learning"
_COMMAND = "uv run scripts/train_value_function.py cfg --exp-name=run0 --resume"


def _manifest(**overrides) -> JobManifest:
    fields = {
        "tpu_name": "v6e-alice-spot-32-0",
        "working_dir": _WORKING_DIR,
        "command": _COMMAND,
        "launcher_host": "workstation",
        "started_at": "2026-08-12T09:00:00Z",
        **overrides,
    }
    return JobManifest(**fields)


def _decide(**overrides):
    kwargs = {
        "tpu_state": "READY",
        "owner_is_ours": True,
        "session_running": False,
        "manifest": None,
        "working_dir": _WORKING_DIR,
        "command": _COMMAND,
        **overrides,
    }
    return decide_adoption(**kwargs)


def test_an_idle_pod_of_ours_starts_the_job():
    assert _decide().action == "start"


def test_the_same_job_already_running_is_adopted_not_restarted():
    """The case the whole module exists for: the launcher died, the job did not.

    Relaunching used to kill the session first, so the obvious way to regain monitoring
    destroyed the run being recovered.
    """
    decision = _decide(session_running=True, manifest=_manifest())
    assert decision.action == "monitor"


def test_adoption_ignores_whitespace_but_not_content():
    """Identity is the normalized command, so reformatting a shell line still adopts.

    Changing a flag does not: a different command is a different job, and reporting one
    run's progress as another's is worse than refusing.
    """
    spaced = _COMMAND.replace(" ", "  ")
    assert _decide(session_running=True, manifest=_manifest(command=spaced)).action == "monitor"
    assert _decide(session_running=True, manifest=_manifest(command=_COMMAND + " --lr=3e-5")).action == "refuse"


def test_a_different_working_dir_is_a_different_job():
    """Same command, another checkout: two runs that would fight over one pod."""
    decision = _decide(session_running=True, manifest=_manifest(working_dir="/home/ada/batch_value_learning"))
    assert decision.action == "refuse"
    assert "/home/ada/batch_value_learning" in decision.reason


def test_an_unidentifiable_running_job_is_never_adopted_or_killed():
    """A live session with no manifest is the pre-manifest case, and both actions are wrong.

    Adopting it would report someone else's output as this run's; starting would kill it.
    """
    decision = _decide(session_running=True, manifest=None)
    assert decision.action == "refuse"
    assert "--restart-existing" in decision.reason


def test_restart_existing_is_the_only_way_to_displace_a_running_job():
    """The old unconditional behaviour, kept but made explicit."""
    assert _decide(session_running=True, manifest=None, restart_existing=True).action == "start"
    assert (
        _decide(session_running=True, manifest=_manifest(command="something else"), restart_existing=True).action
        == "start"
    )


def test_an_unreachable_probe_never_starts_a_job():
    """An unreachable pod looks exactly like an idle one, and the two must not be conflated.

    Starting on top of a live job puts two trainers on the same chips and the same
    checkpoint dir, which corrupts the run rather than merely wasting it.
    """
    decision = _decide(session_running=None)
    assert decision.action == "refuse"
    assert "second job" in decision.reason


def test_an_unreachable_probe_outranks_restart_existing():
    """--restart-existing says "replace what is there", not "act blind".

    It is checked after reachability precisely so an operator who wants a clean restart
    does not also silently opt out of knowing whether the kill landed.
    """
    assert _decide(session_running=None, restart_existing=True).action == "refuse"


@pytest.mark.parametrize("state", ["PREEMPTED", "CREATING", "NOT_FOUND", "UNKNOWN"])
def test_a_pod_that_is_not_ready_is_refused(state):
    assert _decide(tpu_state=state).action == "refuse"


@pytest.mark.parametrize("owner_is_ours", [False, None])
def test_a_pod_that_is_not_ours_is_refused(owner_is_ours):
    """False (another owner) and None (an unparseable name) are the same absence of proof."""
    assert _decide(owner_is_ours=owner_is_ours).action == "refuse"


@pytest.mark.parametrize("owner_is_ours", [False, None])
def test_a_foreign_pod_proceeds_once_cleared(owner_is_ours):
    assert _decide(owner_is_ours=owner_is_ours, allow_foreign_pod=True).action == "start"


def test_adopt_refuses_rather_than_starting_when_there_is_nothing_to_adopt():
    """--adopt asks to attach to a running job. Falling back to starting one would turn a
    typo'd pod name into an unwanted fresh run on an idle pod."""
    decision = _decide(adopt=True, session_running=False)
    assert decision.action == "refuse"
    assert "no job is running" in decision.reason.lower()


def test_every_refusal_explains_itself():
    """A refusal an operator cannot act on is barely better than a crash."""
    for decision in (
        _decide(tpu_state="UNKNOWN"),
        _decide(owner_is_ours=False),
        _decide(session_running=None),
        _decide(session_running=True, manifest=None),
        _decide(session_running=True, manifest=_manifest(command="other")),
        _decide(adopt=True),
    ):
        assert decision.action == "refuse"
        assert len(decision.reason) > 40


def test_manifest_round_trips():
    manifest = _manifest()
    assert JobManifest.from_json(manifest.to_json()) == manifest


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_an_absent_manifest_reads_as_none(text):
    """An empty read is the expected answer for a job started before manifests existed,
    so it is an answer rather than a failure -- the caller refuses on it."""
    assert JobManifest.from_json(text) is None


def test_a_corrupt_manifest_raises_rather_than_reading_as_absent():
    """A file that exists but does not parse means something wrote garbage where the job's
    identity should be. Folding that into "no manifest" would quietly downgrade a
    corrupted pod to a merely unrecognized one."""
    with pytest.raises(ValueError, match="missing required field"):
        JobManifest.from_json('{"tpu_name": "x"}')
    # json.JSONDecodeError subclasses ValueError, so unparseable and incomplete content
    # surface to the caller as one kind of failure.
    with pytest.raises(json.JSONDecodeError):
        JobManifest.from_json("{not json")


_SSH_NOISE = (
    "Warning: Permanently added 'tpu.1.2.3.4' (ED25519) to the list of known hosts.\n"
    "warning: The `tool.uv.dev-dependencies` field is deprecated\n"
)


def test_a_manifest_is_read_through_ssh_banner_noise():
    """gcloud interleaves its own output with the remote command's, so the file never
    arrives alone. Parsing raw stdout strictly would turn one host-key notice into a
    corrupt-manifest error raised out of a launch."""
    manifest = _manifest()
    assert JobManifest.from_ssh_output(_SSH_NOISE + manifest.to_json() + "\n") == manifest


def test_banner_noise_alone_reads_as_no_manifest():
    """A job started before manifests existed produces exactly this: banners, no file."""
    assert JobManifest.from_ssh_output(_SSH_NOISE) is None


def test_noise_tolerance_does_not_soften_the_corruption_check():
    """The point is to separate transport noise from corruption, not to forgive both.

    Content that begins an object and never finishes it, or finishes but lacks fields,
    still raises -- that is garbage where the job's identity should be.
    """
    with pytest.raises(ValueError, match="no complete JSON object"):
        JobManifest.from_ssh_output(_SSH_NOISE + '{"tpu_name": "x", "working_')
    with pytest.raises(ValueError, match="missing required field"):
        JobManifest.from_ssh_output(_SSH_NOISE + '{"tpu_name": "x"}')


def test_unrelated_output_containing_a_brace_is_not_a_corrupt_manifest():
    """A brace anywhere in the output would let ordinary noise be reported as corruption.

    Only a line that OPENS an object where the file's own content would start is evidence
    that a manifest was written and did not survive; anything else is a pod with no
    manifest, which is an answer the caller already handles by refusing.
    """
    assert JobManifest.from_ssh_output("Last login: Tue { welcome }\nnothing here\n") is None
