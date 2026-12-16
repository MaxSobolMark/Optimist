"""The recent past a policy request carries: camera frames and arm states on a history clock that pauses while parked.

The served model reads 16 camera frames over the last 1.5 s and, for experts with a UMI state history, the arms'
states at fixed lags. Both come from the control loop's own observations, pushed once per tick on one clock, so the
video and state histories describe one timeline. The client keeps that clock still while the arms are parked (no plan
running and the arms settled): a request sent after a long wait, say a retry after a rejected chunk, still carries the
last window in which the arms moved instead of a still scene.
"""

import collections
from collections.abc import Callable, Sequence
import concurrent.futures

import numpy as np

from optimist_core import array_typing as at
from optimist_core import past_samples as _past_samples

# The served models' camera history: 16 frames over the 1.5 s before the current one.
DEFAULT_HISTORY_FRAMES = 16
DEFAULT_HISTORY_SECONDS = 1.5


def history_offsets_s(history_seconds: float, num_frames: int) -> list[float]:
    """The history frames' offsets from now, oldest first, on the model's own grid: `num_frames` frames spread evenly
    over the `history_seconds` before the current frame (1.5 s and 16 frames: -1.5, -1.40625, ..., -0.09375)."""
    if history_seconds <= 0.0:
        raise ValueError(f"history_seconds must be positive, got {history_seconds}.")
    if num_frames < 1:
        raise ValueError(f"num_frames must be at least 1, got {num_frames}.")
    spacing = history_seconds / num_frames
    return [-history_seconds + index * spacing for index in range(num_frames)]


class History:
    """The most recent `window_s` of observations (camera frames and arm state), keyed by the caller's history clock.

    Entries hold references to the robot's frames, never copies, so a push costs the control loop a deque append (and,
    with `reduce_frame`, handing the frames over).
    Entries older than the window plus `slack_s` (which keeps the frame nearest the window's far edge) are dropped on
    every push. History times must strictly increase. `mark_episode_start` fences off the states of an earlier episode:
    a state history never reaches back across a reset. States are read off the ticks by the nearest-sample rule the
    training loader's whole-frame lags follow (`past_samples.nearest_sample_indices`).

    With `reduce_frame`, every pushed frame is also handed to it as it arrives (it returns a future of the reduced
    frame, e.g. one resized on a thread pool), so a request reads its history frames already reduced
    (`reduced_frames_at`) instead of reducing them all while the arms wait.
    """

    def __init__(
        self,
        window_s: float,
        slack_s: float = 0.25,
        reduce_frame: Callable[[np.ndarray], concurrent.futures.Future[np.ndarray]] | None = None,
    ) -> None:
        if window_s <= 0.0:
            raise ValueError(f"window_s must be positive, got {window_s}.")
        self._window_s = window_s
        self._slack_s = slack_s
        self._reduce_frame = reduce_frame
        # (history time, frames by camera role, capture time on the robot's clock, state, reduced frames by camera role
        # when the history reduces them)
        self._entries: collections.deque[
            tuple[float, dict[str, np.ndarray], float, np.ndarray, dict[str, concurrent.futures.Future] | None]
        ] = collections.deque()
        self._episode_start_time: float | None = None

    def push(
        self,
        history_time: float,
        images_rgb: dict[str, at.UInt8[np.ndarray, "height width 3"]],
        state: at.Float[np.ndarray, " d"],
        captured_s: float,
    ) -> None:
        if self._entries and history_time <= self._entries[-1][0]:
            raise ValueError(f"History time must increase: {history_time} after {self._entries[-1][0]}.")
        reduced = None
        if self._reduce_frame is not None:
            reduced = {role: self._reduce_frame(frame) for role, frame in images_rgb.items()}
        self._entries.append((history_time, images_rgb, captured_s, np.array(state, dtype=np.float32), reduced))
        while self._entries[0][0] < history_time - self._window_s - self._slack_s:
            self._entries.popleft()

    @property
    def reduces_frames(self) -> bool:
        return self._reduce_frame is not None

    @property
    def latest_time(self) -> float | None:
        return self._entries[-1][0] if self._entries else None

    def mark_episode_start(self) -> None:
        """Count only states pushed after now as the new episode's (camera frames are unaffected). Call it when the
        arms move to a new pose without the loop sampling the motion, as after homing."""
        self._episode_start_time = self.latest_time

    def covers(self, history_time: float, offsets_s: Sequence[float]) -> bool:
        """Whether a frame at least as old as the oldest requested offset has been pushed."""
        return bool(self._entries) and self._entries[0][0] <= history_time + min(offsets_s)

    def frames_at(
        self, history_time: float, offsets_s: Sequence[float], *, clamp_to_start: bool = False
    ) -> tuple[list[dict[str, at.UInt8[np.ndarray, "height width 3"]]], list[float]]:
        """The frames nearest each `history_time + offset`, with the time each was captured on the robot's clock.

        With `clamp_to_start` an offset reaching before the oldest frame takes that frame, as the training loader
        clamps a frame before the episode's start to its first frame; otherwise the history must cover every offset.
        """
        indices = self._indices_at(history_time, offsets_s, clamp_to_start=clamp_to_start)
        return [self._entries[index][1] for index in indices], [float(self._entries[index][2]) for index in indices]

    def reduced_frames_at(
        self, history_time: float, offsets_s: Sequence[float]
    ) -> list[dict[str, concurrent.futures.Future[np.ndarray]]]:
        """`frames_at`'s frames as `reduce_frame` reduces them: futures, some of which may still be running."""
        if self._reduce_frame is None:
            raise ValueError("This history reduces no frames: it was made without reduce_frame.")
        return [self._entries[index][4] for index in self._indices_at(history_time, offsets_s)]

    def _indices_at(
        self, history_time: float, offsets_s: Sequence[float], *, clamp_to_start: bool = False
    ) -> at.Int[np.ndarray, " offsets"]:
        if not self._entries or (not clamp_to_start and not self.covers(history_time, offsets_s)):
            raise ValueError(f"The camera history does not reach back {-min(offsets_s):.3f} s yet.")
        times = np.array([entry[0] for entry in self._entries], dtype=np.float64)
        return _past_samples.nearest_sample_indices(times, history_time + np.asarray(offsets_s, dtype=np.float64))

    def states_at_lags(
        self, history_time: float, lag_seconds: Sequence[float], current_state: at.Float[np.ndarray, " d"]
    ) -> tuple[at.Float[np.ndarray, "lags d"], at.Bool[np.ndarray, " lags"]]:
        """The state `lag` seconds before `history_time` for each lag, in the order given, and which lags are padding.

        A lag reaching before the episode's first sample repeats that sample and is flagged as padding, as the training
        loader flags it (a lag landing on the first sample is real). While the episode has no sample yet (right after a
        reset), the arms are where `current_state` says, so every row is that and every lag is padding.
        """
        entries = [entry for entry in self._entries if self._episode_start_time is None
                   or entry[0] > self._episode_start_time]  # fmt: skip
        if not entries:
            state = np.asarray(current_state, dtype=np.float32)
            return np.tile(state, (len(lag_seconds), 1)), np.ones(len(lag_seconds), dtype=bool)
        times = np.array([entry[0] for entry in entries], dtype=np.float64)
        query_times = history_time - np.asarray(lag_seconds, dtype=np.float64)
        states = np.stack([entry[3] for entry in entries])
        return states[_past_samples.nearest_sample_indices(times, query_times)], _past_samples.before_start(
            query_times, times[0]
        )
