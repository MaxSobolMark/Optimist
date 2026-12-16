import itertools
import json

import pytest

from optimist_data import host_coordination


class _FakeClient:
    def __init__(self, values: dict[int, str]) -> None:
        self.values = values
        self.set_calls = []
        self.barrier_calls = []
        self.delete_calls = []

    def key_value_set(self, key: str, value: str) -> None:
        self.set_calls.append((key, value))

    def wait_at_barrier(self, barrier_id: str, timeout_ms: int, process_ids: tuple[int, ...]) -> None:
        self.barrier_calls.append((barrier_id, timeout_ms, process_ids))

    def blocking_key_value_get(self, key: str, timeout_ms: int) -> str:
        del timeout_ms
        return self.values[int(key.rsplit("/", 1)[-1])]

    def key_value_delete(self, key: str) -> None:
        self.delete_calls.append(key)


@pytest.mark.parametrize("process_index", [0, 1])
def test_allgather_int_uses_distributed_coordination_service(monkeypatch, process_index):
    # Larger than int64, so a device-backed gather would not preserve it exactly.
    large_value = 2**63 + 1
    values = {0: "10", 1: str(large_value), 2: "30"}
    client = _FakeClient(values)
    monkeypatch.setattr(host_coordination.jax, "process_count", lambda: 3)
    monkeypatch.setattr(host_coordination.jax, "process_index", lambda: process_index)
    monkeypatch.setattr(host_coordination._jax_distributed.global_state, "client", client)
    monkeypatch.setattr(host_coordination, "_collective_sequence", itertools.count())

    gathered = host_coordination.allgather_int(int(values[process_index]), stage="disk measurement", timeout_ms=1234)

    assert gathered == (10, large_value, 30)
    assert client.set_calls[0][0].endswith(f"/values/{process_index}")
    assert client.set_calls[0][1] == values[process_index]
    assert [call[1:] for call in client.barrier_calls] == [
        (1234, (0, 1, 2)),
        (1234, (0, 1, 2)),
    ]
    # Process 0 alone deletes every consumed value once all processes have read them.
    expected_deleted = ["0", "1", "2"] if process_index == 0 else []
    assert [key.rsplit("/", 1)[-1] for key in client.delete_calls] == expected_deleted


def test_allgather_int_rejects_nonpositive_timeout_for_one_process(monkeypatch):
    monkeypatch.setattr(host_coordination.jax, "process_count", lambda: 1)

    with pytest.raises(ValueError, match="timeout_ms must be positive"):
        host_coordination.allgather_int(1, stage="single process", timeout_ms=0)


def test_run_coordinated_returns_local_result(monkeypatch):
    monkeypatch.setattr(host_coordination.jax, "process_count", lambda: 1)
    monkeypatch.setattr(host_coordination.jax, "process_index", lambda: 0)

    assert host_coordination.run_coordinated("local operation", lambda: 7, timeout_ms=1234) == 7


def test_run_coordinated_preserves_local_failure(monkeypatch):
    monkeypatch.setattr(host_coordination.jax, "process_count", lambda: 1)
    monkeypatch.setattr(host_coordination.jax, "process_index", lambda: 0)

    def _fail() -> None:
        raise ValueError("broken")

    with pytest.raises(RuntimeError, match="local operation failed on process 0: ValueError: broken") as exc_info:
        host_coordination.run_coordinated("local operation", _fail, timeout_ms=1234)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_run_coordinated_validates_timeout_before_local_operation():
    operation_called = False

    def local_operation() -> None:
        nonlocal operation_called
        operation_called = True

    with pytest.raises(ValueError, match="timeout_ms must be positive"):
        host_coordination.run_coordinated("local operation", local_operation, timeout_ms=0)
    assert not operation_called


def test_run_coordinated_reports_remote_failure_details(monkeypatch):
    client = _FakeClient({0: "", 1: json.dumps(["ValueError", "broken on peer"])})
    monkeypatch.setattr(host_coordination.jax, "process_count", lambda: 2)
    monkeypatch.setattr(host_coordination.jax, "process_index", lambda: 0)
    monkeypatch.setattr(host_coordination._jax_distributed.global_state, "client", client)
    monkeypatch.setattr(host_coordination, "_collective_sequence", itertools.count())

    with pytest.raises(RuntimeError, match="process 1: ValueError: broken on peer"):
        host_coordination.run_coordinated("local operation", lambda: 7, timeout_ms=4321)
    assert all(call[1] == 4321 for call in client.barrier_calls)


def test_barrier_uses_coordination_service_without_key_values(monkeypatch):
    client = _FakeClient({})
    monkeypatch.setattr(host_coordination.jax, "process_count", lambda: 3)
    monkeypatch.setattr(host_coordination.jax, "process_index", lambda: 1)
    monkeypatch.setattr(host_coordination._jax_distributed.global_state, "client", client)
    monkeypatch.setattr(host_coordination, "_collective_sequence", itertools.count())

    host_coordination.barrier(stage="plan ready", timeout_ms=1234)

    assert len(client.barrier_calls) == 1
    assert client.barrier_calls[0][0].startswith("optimist_host_barrier_0_")
    assert client.barrier_calls[0][1:] == (1234, (0, 1, 2))
    assert client.set_calls == []
