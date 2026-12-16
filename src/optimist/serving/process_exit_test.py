import logging
import os

from optimist.serving import process_exit as _process_exit


def test_the_process_ends_with_the_given_exit_code_after_flushing_the_logs(monkeypatch):
    exits = []
    flushed = []
    monkeypatch.setattr(os, "_exit", exits.append)
    monkeypatch.setattr(logging, "shutdown", lambda: flushed.append(True))

    _process_exit.exit_without_unwinding(3)

    assert exits == [3]
    assert flushed == [True]


def test_the_exit_code_defaults_to_a_failure(monkeypatch):
    exits = []
    monkeypatch.setattr(os, "_exit", exits.append)
    monkeypatch.setattr(logging, "shutdown", lambda: None)

    _process_exit.exit_without_unwinding()

    assert exits == [1]
