import subprocess
import types

import pytest

from optimist.tpu import manager


def _vm(name: str, *, state: str = "READY", accelerator_type: str = "v5litepod-64") -> dict[str, str]:
    return {
        "name": name,
        "state": state,
        "acceleratorType": accelerator_type,
    }


def test_availability_check_uses_configured_ssh_user(monkeypatch) -> None:
    ssh_calls: list[dict[str, object]] = []

    def _ssh_command(*args, **kwargs):
        ssh_calls.append(kwargs)
        return types.SimpleNamespace(stdout="")

    monkeypatch.setattr(manager, "ssh_command", _ssh_command)

    assert manager.is_tpu_available(
        "v5e-alice-64-0",
        "europe-west4-b",
        "test-project",
        ssh_user="alice",
    )
    assert [call["ssh_user"] for call in ssh_calls] == ["alice"]
    # An unreachable pod is an answer here ("not available"), not an exception.
    assert ssh_calls[0]["check"] is False


_SHARED_ZONE_FLEET = [
    _vm("v5e-tpu-64-0"),
    _vm("v5e-tpu-64-1"),
    _vm("v5e-vansh-spot-128-1", accelerator_type="v5litepod-128"),
    _vm("v5e-ada-64-0"),
    _vm("v5e-ada-spot-64-0"),
    _vm("v5e-carol-spot-64"),
]


@pytest.mark.parametrize(
    ("user", "spot", "profile", "expected"),
    [
        ("ada", False, None, "v5e-ada-64-0"),
        ("ada", True, None, "v5e-ada-spot-64-0"),
        ("bob", None, "europe-v5e-spot", None),
    ],
)
def test_find_available_tpu_scopes_to_owner_and_capacity(monkeypatch, user, spot, profile, expected) -> None:
    monkeypatch.setattr(manager, "list_tpus", lambda zone, project: list(_SHARED_ZONE_FLEET))
    monkeypatch.setattr(manager, "is_tpu_available", lambda name, zone, project, **kwargs: True)

    assert manager.find_available_tpu("v5e-64", user=user, spot=spot, profile=profile) == expected


def test_cleanup_preempted_only_deletes_matching_owner_and_capacity(monkeypatch) -> None:
    preempted = [
        _vm("v5e-ada-64-0", state="PREEMPTED"),
        _vm("v5e-tpu-64-0", state="PREEMPTED"),
        _vm("v5e-ada-spot-64-0", state="PREEMPTED"),
    ]
    monkeypatch.setattr(manager, "list_tpus", lambda zone, project: list(preempted))
    monkeypatch.setattr(manager, "list_queued_resources", lambda *args, **kwargs: [])
    deleted: list[str] = []
    monkeypatch.setattr(manager, "delete_tpu_vm", lambda name, zone, project: deleted.append(name))
    monkeypatch.setattr(manager, "delete_queued_resource", lambda name, zone, project: deleted.append(name))

    manager.cleanup_preempted("v5e-64", user="ada", spot=False)

    assert deleted == ["v5e-ada-64-0"]


def test_cleanup_preempted_scopes_queued_resources(monkeypatch) -> None:
    queued_resources = [
        {"name": "v5e-ada-spot-64-0", "state": {"state": "SUSPENDED"}},
        {"name": "v5e-ada-64-0", "state": {"state": "SUSPENDED"}},
        {"name": "v5e-other-spot-64-0", "state": {"state": "SUSPENDED"}},
    ]
    monkeypatch.setattr(manager, "list_tpus", lambda zone, project: [])
    monkeypatch.setattr(manager, "list_queued_resources", lambda *args, **kwargs: queued_resources)
    deleted: list[str] = []
    monkeypatch.setattr(manager, "delete_queued_resource", lambda name, zone, project: deleted.append(name))

    manager.cleanup_preempted("v5e-64", user="ada", spot=True)

    assert deleted == ["v5e-ada-spot-64-0"]


def test_create_tpu_uses_user_owner_and_next_free_index(monkeypatch) -> None:
    coexisting = [
        _vm("v5e-ada-64-0"),
        _vm("v5e-bob-spot-64-0"),
    ]
    monkeypatch.setattr(manager, "list_queued_resources", lambda *args, **kwargs: [])
    monkeypatch.setattr(manager, "list_tpus", lambda zone, project: list(coexisting))
    created: dict[str, object] = {}
    monkeypatch.setattr(manager, "create_queued_resource", lambda **kwargs: created.update(kwargs))

    name = manager.create_tpu("v5e-64", user="bob", profile="europe-v5e-spot")

    assert name == "v5e-bob-spot-64-1"
    assert created["spot"] is True
    assert created["reserved"] is False


def test_create_tpu_takes_the_next_index_when_a_concurrent_launch_claims_the_name(monkeypatch) -> None:
    """Two launches scanning the same fleet pick the same index; the queued-resource
    API's name uniqueness is the real arbiter, so a rejected create means the name is
    taken and the next index is tried -- not that the launch dies."""
    monkeypatch.setattr(manager, "list_queued_resources", lambda *args, **kwargs: [])
    monkeypatch.setattr(manager, "list_tpus", lambda zone, project: [])
    created: list[str] = []

    def _create(**kwargs):
        if kwargs["name"] == "v5e-ada-spot-64-0":
            raise subprocess.CalledProcessError(
                1, ["gcloud"], stderr="ERROR: (gcloud.compute.tpus.queued-resources.create) already exists"
            )
        created.append(kwargs["name"])

    monkeypatch.setattr(manager, "create_queued_resource", _create)

    assert manager.create_tpu("v5e-64", user="ada", profile="europe-v5e-spot") == "v5e-ada-spot-64-1"
    assert created == ["v5e-ada-spot-64-1"]


def test_create_tpu_propagates_errors_that_are_not_name_conflicts(monkeypatch) -> None:
    """Only a name collision advances the index; a quota or permission failure must
    surface immediately rather than be retried under a different name."""
    monkeypatch.setattr(manager, "list_queued_resources", lambda *args, **kwargs: [])
    monkeypatch.setattr(manager, "list_tpus", lambda zone, project: [])

    def _create(**kwargs):
        raise subprocess.CalledProcessError(1, ["gcloud"], stderr="ERROR: quota exceeded for SPOT_TPU_V5E")

    monkeypatch.setattr(manager, "create_queued_resource", _create)

    with pytest.raises(subprocess.CalledProcessError):
        manager.create_tpu("v5e-64", user="ada", profile="europe-v5e-spot")


def test_create_named_tpu_uses_profile_capacity(monkeypatch) -> None:
    created: dict[str, object] = {}
    monkeypatch.setattr(manager, "create_queued_resource", lambda **kwargs: created.update(kwargs))

    manager.create_named_tpu(
        "custom-v5e",
        "v5e-64",
        user="bob",
        profile="europe-v5e-spot",
    )

    assert created["name"] == "custom-v5e"
    assert created["spot"] is True
    assert created["reserved"] is False


def test_wait_for_tpu_ready_returns_false_promptly_on_a_failed_queued_resource(monkeypatch) -> None:
    """A FAILED queued resource (a rejected capacity request) never becomes READY -- the
    name stays held until the resource is force-deleted -- so polling out the full
    timeout would just burn `timeout` seconds on a foregone conclusion.

    Pinning time.sleep to raise is what ties this to the FAILED branch specifically: a
    large timeout with real polling disabled would still eventually return False if that
    branch were deleted (nothing else changes the mocked state), just after looping
    until the deadline instead of promptly -- masking the regression. With sleep
    forbidden, deleting the FAILED branch makes the loop fall through to it and the test
    fails loudly instead of passing on an unrelated return path.
    """
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: manager.TPU_STATE_NOT_FOUND)
    monkeypatch.setattr(manager, "describe_queued_resource", lambda name, zone, project: {"state": {"state": "FAILED"}})

    def _must_not_sleep(seconds):
        raise AssertionError("wait_for_tpu_ready must not poll again after a FAILED queued resource")

    monkeypatch.setattr(manager.time, "sleep", _must_not_sleep)

    assert manager.wait_for_tpu_ready("v6e-alice-spot-8-0", "us-central1-b", "your-gcp-project", timeout=600) is False


def test_wait_for_queue_name_free_reissues_the_delete_until_the_name_frees(monkeypatch) -> None:
    """A delete issued during SUSPENDING is rejected and leaves the resource parked in SUSPENDED,
    so polling alone would wait out the whole timeout."""
    now = [0.0]
    delete_attempts = [0]
    poll_interval, redelete_interval = 10, 60
    monkeypatch.setattr(manager.time, "time", lambda: now[0])
    monkeypatch.setattr(manager.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(
        manager,
        "describe_queued_resource",
        lambda *_args: None if delete_attempts[0] >= 1 else {"state": {"state": "SUSPENDED"}},
    )

    def _delete_queue(*_args) -> None:
        delete_attempts[0] += 1

    monkeypatch.setattr(manager, "delete_queued_resource", _delete_queue)

    freed = manager.wait_for_queue_name_free(
        "parked", "zone", "project", timeout=1000, poll_interval=poll_interval, redelete_interval=redelete_interval
    )

    assert freed
    assert delete_attempts == [1]
    # The redelete fires on the poll at t=redelete_interval; the following poll sees the name free.
    assert now[0] == redelete_interval + poll_interval


def test_wait_for_queue_name_free_survives_a_failed_redelete(monkeypatch) -> None:
    now = [0.0]
    delete_attempts = [0]
    monkeypatch.setattr(manager.time, "time", lambda: now[0])
    monkeypatch.setattr(manager.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(manager, "describe_queued_resource", lambda *_args: {"state": {"state": "SUSPENDED"}})

    def _delete_queue(*_args) -> None:
        delete_attempts[0] += 1
        raise RuntimeError("resource is changing state")

    monkeypatch.setattr(manager, "delete_queued_resource", _delete_queue)

    freed = manager.wait_for_queue_name_free(
        "parked", "zone", "project", timeout=100, poll_interval=10, redelete_interval=60
    )

    assert not freed
    assert delete_attempts == [1]


def test_wait_for_queue_name_free_only_redeletes_when_asked(monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr(manager.time, "time", lambda: now[0])
    monkeypatch.setattr(manager.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(manager, "describe_queued_resource", lambda *_args: {"state": {"state": "SUSPENDED"}})
    monkeypatch.setattr(manager, "delete_queued_resource", lambda *_args: pytest.fail("unexpected delete"))

    assert not manager.wait_for_queue_name_free("parked", "zone", "project", timeout=100, poll_interval=10)


def test_is_tpu_preempted_recognizes_vm_state_without_querying_queue(monkeypatch) -> None:
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: "PREEMPTED")

    def _unexpected_queue_query(*args, **kwargs):
        raise AssertionError("queue should not be queried for a PREEMPTED VM")

    monkeypatch.setattr(manager, "describe_queued_resource", _unexpected_queue_query)

    assert manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")


def test_is_tpu_preempted_recognizes_unhealthy_maintenance(monkeypatch) -> None:
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: "READY")
    monkeypatch.setattr(
        manager,
        "describe_tpu",
        lambda name, zone, project: {"state": "READY", "health": "UNHEALTHY_MAINTENANCE"},
    )

    assert manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")


def test_is_tpu_preempted_recognizes_suspended_queue_after_vm_disappears(monkeypatch) -> None:
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: manager.TPU_STATE_NOT_FOUND)
    monkeypatch.setattr(
        manager,
        "describe_queued_resource",
        lambda name, zone, project: {"state": {"state": "SUSPENDED", "stateInitiator": "SERVICE"}},
    )

    assert manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")


@pytest.mark.parametrize("vm_state", ["DELETING", manager.TPU_STATE_NOT_FOUND])
def test_is_tpu_preempted_recognizes_service_suspension_in_progress(monkeypatch, vm_state) -> None:
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: vm_state)
    monkeypatch.setattr(
        manager,
        "describe_queued_resource",
        lambda name, zone, project: {"state": {"state": "SUSPENDING", "stateInitiator": "SERVICE"}},
    )

    assert manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")


@pytest.mark.parametrize(
    "queued_resource",
    [
        None,
        {"state": {"state": "ACTIVE"}},
        {"state": {"state": "WAITING"}},
        {"state": {"state": "SUSPENDED", "stateInitiator": "USER"}},
    ],
)
def test_is_tpu_preempted_rejects_non_suspended_queue_after_vm_disappears(monkeypatch, queued_resource) -> None:
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: manager.TPU_STATE_NOT_FOUND)
    monkeypatch.setattr(manager, "describe_queued_resource", lambda name, zone, project: queued_resource)

    assert not manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")


def test_is_tpu_preempted_does_not_act_on_unknown_state(monkeypatch) -> None:
    """An unreadable state must not be read as a preemption verdict: preemption licenses
    recreation, and no action follows from an answer we do not have."""
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: manager.TPU_STATE_UNKNOWN)

    def _unexpected_queue_query(*args, **kwargs):
        raise AssertionError("queue should not be queried on an unreadable VM state")

    monkeypatch.setattr(manager, "describe_queued_resource", _unexpected_queue_query)

    assert not manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")


def test_is_tpu_preempted_prefers_live_vm_state_over_queue(monkeypatch) -> None:
    monkeypatch.setattr(manager, "get_tpu_state", lambda name, zone, project: "READY")
    monkeypatch.setattr(manager, "describe_tpu", lambda name, zone, project: {"state": "READY", "health": "HEALTHY"})

    def _unexpected_queue_query(*args, **kwargs):
        raise AssertionError("queue should not be queried while the VM exists")

    monkeypatch.setattr(manager, "describe_queued_resource", _unexpected_queue_query)

    assert not manager.is_tpu_preempted("v6e-ada-spot-64-0", "us-east1-d", "test-project")
