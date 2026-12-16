import os
import pickle
import selectors
import socket
import struct
import threading

import pytest

from optimist.policies import interactive_mot_policy as _interactive
from optimist.serving import mirroring as _mirroring


class _RecordingPolicy:
    def __init__(self, reply=None, failure: Exception | None = None):
        self.requests = []
        self._reply = reply if reply is not None else {"actions": "local"}
        self._failure = failure

    def infer(self, obs):
        self.requests.append(obs)
        if self._failure is not None:
            raise self._failure
        return self._reply

    def reset(self):
        pass


def _assert_nothing_unread(connection: socket.socket) -> None:
    """A follower that has finished has closed its end, so anything but EOF is an acknowledgment left unread."""
    assert connection.recv(1, socket.MSG_DONTWAIT) == b""


def _start_followers(behaviours):
    """One in-process follower per behavior; each records its request and answers with its acknowledgment."""
    leader_ends = []
    received = []
    threads = []

    def follow(connection, acknowledgement):
        request = pickle.loads(_mirroring.recv_message(connection))
        received.append(request)
        if acknowledgement is None:
            connection.close()
            return
        _mirroring.send_message(connection, pickle.dumps(acknowledgement))

    for acknowledgement in behaviours:
        leader_end, follower_end = socket.socketpair()
        thread = threading.Thread(target=follow, args=(follower_end, acknowledgement))
        thread.start()
        leader_ends.append(leader_end)
        threads.append(thread)
    return leader_ends, received, threads


def test_the_leader_forwards_each_request_to_every_follower_and_reads_every_acknowledgement():
    leader_ends, received, threads = _start_followers(["ok", "ok", "ok"])
    local = _RecordingPolicy()
    leader = _mirroring.MirrorLeaderPolicy(local, leader_ends, ["w5:9100", "w6:9100", "w7:9100"])

    reply = leader.infer({"prompt": "take apart the blocks", "values": [1, 2, 3]})
    for thread in threads:
        thread.join(timeout=5)

    assert reply == {"actions": "local"}
    assert len(local.requests) == 1
    assert received == [local.requests[0]] * 3
    for connection in leader_ends:
        _assert_nothing_unread(connection)


def test_a_choose_request_is_served_by_the_leader_alone_while_a_mirrored_request_holds_the_link():
    leader_ends, received, threads = _start_followers(["ok"])
    local = _RecordingPolicy()
    leader = _mirroring.MirrorLeaderPolicy(
        local, leader_ends, ["w5:9100"], runs_on_devices=_interactive.runs_on_devices
    )
    choose = {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "s", "candidate_index": 0}

    choose_replies = []
    with leader._lock:
        choose_request = threading.Thread(target=lambda: choose_replies.append(leader.infer(choose)))
        choose_request.start()
        choose_request.join(timeout=5)
        assert not choose_request.is_alive()

    assert choose_replies == [{"actions": "local"}]
    assert local.requests == [choose]
    leader.infer({"prompt": "p"})
    for thread in threads:
        thread.join(timeout=5)
    assert received == [{"prompt": "p"}]


def test_without_a_device_request_classifier_every_request_is_mirrored():
    leader_ends, received, threads = _start_followers(["ok"])
    leader = _mirroring.MirrorLeaderPolicy(_RecordingPolicy(), leader_ends, ["w5:9100"])
    choose = {_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "s", "candidate_index": 0}

    leader.infer(choose)
    for thread in threads:
        thread.join(timeout=5)

    assert received == [choose]


def test_unknown_interactive_mode_never_reaches_the_mirror_group():
    local = _RecordingPolicy()
    connection, peer = socket.socketpair()
    with connection, peer:
        leader = _mirroring.MirrorLeaderPolicy(
            local,
            [connection],
            runs_on_devices=_interactive.runs_on_devices,
            on_fatal=lambda: pytest.fail("unexpected restart"),
        )
        connection.settimeout(1)
        with pytest.raises(ValueError, match="Unknown interactive_mode"):
            leader.infer({_interactive.MODE_KEY: "invalid"})
        with pytest.raises(BlockingIOError):
            peer.recv(1, socket.MSG_DONTWAIT)
    assert not local.requests


@pytest.mark.parametrize("failure", ["disconnect", "invalid", "negative"])
@pytest.mark.parametrize("partial", [b"", b"\0", struct.pack("!Q", 10) + b"part"], ids=["silent", "header", "body"])
def test_a_follower_failure_does_not_wait_for_other_peers(monkeypatch, caplog, failure, partial):
    stalled, stalled_peer = socket.socketpair()
    failed, failed_peer = socket.socketpair()
    last, silent_peer = socket.socketpair()
    fatal = []
    with stalled, stalled_peer, failed, failed_peer, last, silent_peer:
        # Stage a partial frame first, then signal the failure. Never let a regression hang this test.
        for connection in (stalled, failed, last):
            connection.settimeout(0)
        poll = selectors.DefaultSelector.select
        events = iter(["partial", failure] if partial else [failure])

        def select_ready(selector):
            event = next(events, None)
            assert event is not None, "the leader kept waiting after the failure"
            if event == "partial":
                stalled_peer.sendall(partial)
            elif event == "disconnect":
                failed_peer.shutdown(socket.SHUT_WR)
            elif event == "invalid":
                _mirroring.send_message(failed_peer, b"")
            else:
                _mirroring.send_message(failed_peer, pickle.dumps("ValueError: boom"))
            ready = poll(selector, timeout=1)
            assert ready
            return ready

        monkeypatch.setattr(selectors.DefaultSelector, "select", select_ready)
        leader = _mirroring.MirrorLeaderPolicy(
            _RecordingPolicy(), [stalled, failed, last], ["w5", "w6", "w7"], on_fatal=lambda: fatal.append(True)
        )
        expected = {"disconnect": ConnectionError, "invalid": EOFError, "negative": RuntimeError}
        with pytest.raises(expected[failure]):
            leader.infer({"prompt": "p"})
        assert fatal == [True]
        if failure == "negative":
            assert "Mirror follower w6 failed: ValueError: boom" in caplog.text
        for peer in (stalled_peer, failed_peer, silent_peer):
            peer.settimeout(1)
            assert pickle.loads(_mirroring.recv_message(peer)) == {"prompt": "p"}


def test_a_success_needs_every_complete_acknowledgement(monkeypatch):
    first, first_peer = socket.socketpair()
    second, second_peer = socket.socketpair()
    payload = pickle.dumps("ok")
    frame = struct.pack("!Q", len(payload)) + payload
    parts = iter([(first_peer, frame[:3]), (second_peer, frame), (first_peer, frame[3:10]), (first_peer, frame[10:])])
    poll = selectors.DefaultSelector.select

    def select_ready(selector):
        peer, part = next(parts)
        peer.sendall(part)
        return poll(selector, timeout=1)

    with first, first_peer, second, second_peer:
        for connection in (first, second):
            connection.settimeout(0)
        monkeypatch.setattr(selectors.DefaultSelector, "select", select_ready)
        leader = _mirroring.MirrorLeaderPolicy(
            _RecordingPolicy(), [first, second], on_fatal=lambda: pytest.fail("unexpected restart")
        )
        assert leader.infer({"prompt": "p"}) == {"actions": "local"}
        assert next(parts, None) is None
        for connection in (first, second):
            with pytest.raises(BlockingIOError):
                connection.recv(1)


def test_a_local_failure_after_dispatch_stops_without_waiting_for_a_blocked_follower():
    connection, peer = socket.socketpair()
    fatal = []
    with connection, peer:
        connection.settimeout(0)
        leader = _mirroring.MirrorLeaderPolicy(
            _RecordingPolicy(failure=RuntimeError("local failure")), [connection], on_fatal=lambda: fatal.append(True)
        )
        with pytest.raises(RuntimeError, match="local failure"):
            leader.infer({"prompt": "p"})
        assert fatal == [True]
        peer.settimeout(1)
        assert pickle.loads(_mirroring.recv_message(peer)) == {"prompt": "p"}


def test_a_send_failure_is_fatal_to_the_leader_and_skips_the_local_call():
    # Only the first follower can receive a request. Observe the last link directly so no follower thread
    # waits forever for a message that must never come.
    (first,), received, (thread,) = _start_followers(["ok"])
    broken = socket.socket()
    broken.close()
    last, peer = socket.socketpair()
    with first, last, peer:
        local = _RecordingPolicy()
        fatal = []
        leader = _mirroring.MirrorLeaderPolicy(
            local, [first, broken, last], ["w5:9100", "w6:9100", "w7:9100"], on_fatal=lambda: fatal.append(True)
        )

        with pytest.raises(OSError, match="Bad file descriptor"):
            leader.infer({"prompt": "p"})
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert fatal == [True]
        assert local.requests == []
        assert received == [{"prompt": "p"}]
        last.close()
        _assert_nothing_unread(peer)


def test_a_local_failure_after_dispatch_is_fatal_even_when_the_follower_succeeded():
    leader_ends, _, threads = _start_followers(["ok"])
    fatal = []
    leader = _mirroring.MirrorLeaderPolicy(
        _RecordingPolicy(failure=OSError("local disk")), leader_ends, ["w5:9100"], on_fatal=lambda: fatal.append(True)
    )

    with pytest.raises(OSError, match="local disk"):
        leader.infer({"prompt": "p"})
    threads[0].join(timeout=5)

    assert fatal == [True]


def test_a_leader_only_failure_neither_dispatches_nor_restarts_the_group():
    connection, peer = socket.socketpair()
    with connection, peer:
        leader = _mirroring.MirrorLeaderPolicy(
            _RecordingPolicy(failure=KeyError("expired")),
            [connection],
            runs_on_devices=_interactive.runs_on_devices,
            on_fatal=lambda: pytest.fail("a leader-only request cannot desynchronize the group"),
        )
        with pytest.raises(KeyError, match="expired"):
            leader.infer({_interactive.MODE_KEY: _interactive.CHOOSE, "session_id": "old", "candidate_index": 0})
        with pytest.raises(BlockingIOError):
            peer.recv(1, socket.MSG_DONTWAIT)


def test_the_default_fatal_action_exits_non_zero(monkeypatch):
    exits = []
    monkeypatch.setattr(os, "_exit", exits.append)
    leader_end, follower_end = socket.socketpair()
    leader_end.close()
    leader = _mirroring.MirrorLeaderPolicy(_RecordingPolicy(), [leader_end])

    with pytest.raises(OSError, match="Bad file descriptor"):
        leader.infer({"prompt": "p"})
    follower_end.close()

    assert exits == [1]


def test_a_leader_needs_a_follower_for_each_address():
    with pytest.raises(ValueError, match="at least one follower"):
        _mirroring.MirrorLeaderPolicy(_RecordingPolicy(), [])
    leader_end, follower_end = socket.socketpair()
    with pytest.raises(ValueError, match="one address per follower"):
        _mirroring.MirrorLeaderPolicy(_RecordingPolicy(), [leader_end], ["a:1", "b:2"])
    leader_end.close()
    follower_end.close()
