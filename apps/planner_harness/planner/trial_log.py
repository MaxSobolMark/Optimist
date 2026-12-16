"""Per-request artifacts and live progress lines of a trial's planner broker.

A trial directory holds `run.json` (its settings), `events.jsonl` (every planner event, timestamped) and one
`request-NNNN/` directory per rig request with the request (`observation.json`), the reply (`decision.json`) and a
directory per model turn with its exact prompt, attachments, raw reply and status.
"""

import contextvars
import datetime
import json
import pathlib


def timestamp() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")


def save_json(path: pathlib.Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class RequestLog:
    def __init__(self, run_dir: pathlib.Path, number: int) -> None:
        self.number = number
        self.run_dir = run_dir
        self.path = run_dir / f"request-{number:04d}"
        self.path.mkdir()
        self.turn = 0

    def record(self, kind: str, message: str, **fields) -> None:
        now = timestamp()
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(time=now, request=self.number, event=kind, message=message, **fields)) + "\n")
        print(f"[{now[11:19]} | request {self.number}] {message}", flush=True)

    def start_turn(self, provider: str) -> pathlib.Path:
        self.turn += 1
        path = self.path / f"{provider}-{self.turn:02d}"
        path.mkdir()
        return path


current_request: contextvars.ContextVar[RequestLog | None] = contextvars.ContextVar("current_request", default=None)


def report(kind: str, message: str, **fields) -> None:
    log = current_request.get()
    if log is not None:
        log.record(kind, message, **fields)


def record_usage(provider: str, model: str, role: str, **counts) -> None:
    """Append one model call's token usage to the trial's usage.jsonl (nothing outside a request: tests, probes).

    `role` is what the call was for: planner or checker (until and failure checks). Each provider reports what it
    can."""
    log = current_request.get()
    if log is None:
        return
    row = {"time": timestamp(), "request": log.number, "provider": provider, "model": model, "role": role}
    row.update({key: value for key, value in counts.items() if value is not None})
    with (log.run_dir / "usage.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
