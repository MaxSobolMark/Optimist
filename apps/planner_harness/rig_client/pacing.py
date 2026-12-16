"""Asynchronous execution: when a server that asks for it gets its next request, and how its chunk takes over.

By default the rig client is stop-and-go: a chunk runs to its end, the arms settle, and the next request goes out
while they hold. A server whose metadata carries `async_execution` (Dream-1's bridge, `dream_bridge.py`) is instead
asked for its next chunk while the arms still run the current one, as Dream's own station does (`dream.pacing` in
Dream's SDK, which this follows):

- `execution_horizon`: rows of each chunk the arms run before the next takes over; the rows past it are runway, run
  only when the next chunk is late;
- `sync_above_ms`: the round trip past which the client goes stop-and-go (sync) instead: every row of a chunk runs,
  then the arms hold through the next request.

The mode follows the median of the last `RTT_WINDOW` round trips, so one slow reply does not flip it. In async the
next request goes out once the rows run of the current chunk plus the rows the shortest recent round trip will take
reach the execution horizon, so the reply lands as the arms finish those rows, or once the rows left are worth less
than that round trip plus `RUNWAY_MARGIN_S`. Its chunk then replaces the current one's tail (`rows_to_skip`): row k
of a chunk is the target for k rows after its observation, so the rows the arms ran since the observation are past.
"""

import collections
import dataclasses
import math
import statistics

ASYNC_METADATA_KEY = "async_execution"
RTT_WINDOW = 5
RUNWAY_MARGIN_S = 0.25
ASYNC = "async"
SYNC = "sync"


@dataclasses.dataclass(frozen=True)
class AsyncExecution:
    """A server's `async_execution` metadata: rows run per chunk in async, and the round trip past which it is sync."""

    execution_horizon: int
    sync_above_ms: float

    @classmethod
    def from_metadata(cls, metadata: dict) -> "AsyncExecution | None":
        spec = metadata.get(ASYNC_METADATA_KEY)
        if spec is None:
            return None
        execution = cls(int(spec["execution_horizon"]), float(spec["sync_above_ms"]))
        if execution.execution_horizon < 1 or execution.sync_above_ms <= 0:
            raise ValueError(f"A server's {ASYNC_METADATA_KEY} needs a positive execution_horizon and sync_above_ms, "
                             f"got {spec}.")  # fmt: skip
        return execution


class Pacer:
    """Measures the round trips of a server that executes asynchronously and says when its next request is due."""

    def __init__(self, execution: AsyncExecution) -> None:
        self.execution = execution
        self._recent_rtt_s: collections.deque[float] = collections.deque(maxlen=RTT_WINDOW)

    @property
    def mode(self) -> str:
        """`ASYNC` or `SYNC`, by the median of the recent round trips; `ASYNC` before the first."""
        if not self._recent_rtt_s:
            return ASYNC
        return SYNC if statistics.median(self._recent_rtt_s) * 1e3 > self.execution.sync_above_ms else ASYNC

    def record(self, rtt_s: float) -> None:
        """Take one successful request's round trip, seconds."""
        self._recent_rtt_s.append(rtt_s)

    def refill_due(self, executed_rows: float, remaining_rows: float, rate_hz: float) -> bool:
        """Whether the next request should go out now, none being in flight, with `executed_rows` of the running
        chunk run since it took over and `remaining_rows` of it left, at `rate_hz` rows per second."""
        if remaining_rows <= 0:
            return True
        if self.mode == SYNC:
            return False
        rtt_s = min(self._recent_rtt_s, default=0.0)
        lead_rows = math.ceil(rtt_s * rate_hz)
        return (executed_rows + lead_rows >= self.execution.execution_horizon
                or remaining_rows / rate_hz <= rtt_s + RUNWAY_MARGIN_S)  # fmt: skip


def rows_to_skip(observed_s: float, now_s: float, moving_s: float, rate_hz: float) -> int:
    """Rows of a chunk observed at `observed_s` that are past when it takes over at `now_s`: the rows the arms ran
    since the observation (`moving_s` of the time between them was spent running a chunk), never more than the rows
    due by wall time. After a hold the chunk resumes where the arms stopped instead of jumping ahead to where they
    would have been."""
    due = round((now_s - observed_s) * rate_hz)
    return min(round(moving_s * rate_hz), due)
