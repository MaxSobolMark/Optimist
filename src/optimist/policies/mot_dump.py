"""Server-side diagnostic dump for a served `MotPolicy`.

`MotPolicy.infer` omits the generated future latents and transformed current observation frame
from its reply; `DumpingMotPolicy` writes these and any historical conditioning frames, one
`request_<index:05d>.npz` per `infer()` call under `dump_dir`, plus one line per request appended
to `dump_dir/manifest.jsonl`. A policy loaded with its VAE decoder can reconstruct pixels
using `MotPolicy.decode_future_latents` and the dumped history followed by the current frame.

Writing happens on a background thread, outside the inference call. Write failures are caught
and logged rather than propagated, so dump failures do not turn a successful inference into a
websocket error.
"""

import dataclasses
import json
import logging
import os
import pathlib
import queue
import threading
import time
from typing import Any, override
import uuid

import numpy as np

from optimist.policies import mot_policy as _mot_policy
from optimist_client import base_policy as _base_policy
import optimist_core.array_typing as at

logger = logging.getLogger(__name__)

_MANIFEST_FILENAME = "manifest.jsonl"


def next_request_index_from_dump_dir(dump_dir: pathlib.Path) -> int:
    """One past the highest `request_<index>.npz` already under `dump_dir`, else 0.

    Lets a server restarted into a pre-existing `dump_dir` (e.g. the same `DUMP_DIR` reused later
    the same day) keep appending rather than overwriting `request_00000.npz` and duplicating
    indices in `manifest.jsonl`.
    """
    existing_indices = [int(path.stem.removeprefix("request_")) for path in dump_dir.glob("request_*.npz")]
    return max(existing_indices, default=-1) + 1


@dataclasses.dataclass(frozen=True)
class DumpRecord:
    """Everything one `infer()` call needs to write its `request_<index>.npz` and manifest line."""

    request_index: int
    future_video_latents: at.Float[np.ndarray, "latent_channels latent_frames latent_height latent_width"] | None
    # Current conditioning frame in [-1, 1].
    observation_video: at.Float[np.ndarray, "3 1 height width"] | None
    state: at.Float[np.ndarray, " state_dim"] | None
    actions: at.Float[np.ndarray, "action_horizon action_dim"]
    prompt: str
    wall_time_recv: float
    policy_timing: dict[str, float]
    observation_history_video: at.Float[np.ndarray, "3 history_frames height width"] | None = None


def write_dump_record(
    dump_dir: pathlib.Path, record: DumpRecord, *, extra_manifest_fields: dict[str, Any] | None = None
) -> None:
    """Write one request's `.npz` (atomically) and append its manifest line.

    `extra_manifest_fields` are merged into the manifest line after the standard keys, for a
    caller that has more to say about the request (e.g. which of several candidates it was).
    """
    state = record.state
    if state is None:
        state = np.full((16,), np.nan, dtype=np.float32)

    payload = {
        "future_video_latents": np.asarray(record.future_video_latents, dtype=np.float32),
        "observation_video": np.asarray(record.observation_video, dtype=np.float32),
        "state": np.asarray(state, dtype=np.float32),
        "actions": np.asarray(record.actions, dtype=np.float32),
        "prompt": np.array(record.prompt),
        "wall_time_recv": np.float64(record.wall_time_recv),
        "policy_timing": json.dumps(record.policy_timing),
        "request_index": np.int64(record.request_index),
    }

    if record.observation_history_video is not None:
        payload["observation_history_video"] = np.asarray(record.observation_history_video, dtype=np.float32)

    final_path = dump_dir / f"request_{record.request_index:05d}.npz"
    temporary_path = final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("wb") as f:
            np.savez(f, **payload)
        os.replace(temporary_path, final_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    manifest_line = {
        "request_index": record.request_index,
        "wall_time_recv": record.wall_time_recv,
        "prompt": record.prompt,
        "file": final_path.name,
        **(extra_manifest_fields or {}),
    }
    with (dump_dir / _MANIFEST_FILENAME).open("a") as f:
        f.write(json.dumps(manifest_line) + "\n")


class DumpingMotPolicy(_base_policy.BasePolicy):
    """Wraps a `MotPolicy`, queuing request diagnostics for a background writer.

    `infer()` returns exactly what the wrapped `MotPolicy.infer` would return; the dump is a
    side effect and never changes the reply, and a failure while writing it is caught and logged
    rather than raised.
    """

    def __init__(self, inner: _mot_policy.MotPolicy, dump_dir: str | pathlib.Path) -> None:
        self._inner = inner
        self._dump_dir = pathlib.Path(dump_dir)
        self._dump_dir.mkdir(parents=True, exist_ok=True)
        self._next_request_index = next_request_index_from_dump_dir(self._dump_dir)
        logger.info(
            "Dumping MoT diagnostics to %s, starting at request_index=%d.",
            self._dump_dir,
            self._next_request_index,
        )
        self._queue: queue.Queue[DumpRecord | None] = queue.Queue()
        self._writer_thread = threading.Thread(target=self._drain_queue, name="mot-dump-writer", daemon=True)
        self._writer_thread.start()

    @override
    def infer(self, obs: dict) -> dict:
        wall_time_recv = time.time()
        diagnostics = self._inner.infer_with_diagnostics(obs, decode_future=False)
        outputs = _mot_policy.outputs_from_diagnostics(diagnostics)

        try:
            request_index = self._next_request_index
            self._next_request_index += 1
            record = DumpRecord(
                request_index=request_index,
                future_video_latents=diagnostics.future_video_latents,
                observation_video=diagnostics.observation_video,
                observation_history_video=diagnostics.observation_history_video,
                state=diagnostics.transformed_state,
                actions=diagnostics.selected_actions,
                prompt=str(obs.get("prompt", "")),
                wall_time_recv=wall_time_recv,
                policy_timing=dict(diagnostics.policy_timing),
            )
            self._queue.put(record)
        except Exception:
            logger.exception("Failed to queue MoT diagnostic dump for request.")

        return outputs

    @override
    def reset(self) -> None:
        self._inner.reset()

    @property
    def metadata(self) -> dict[str, Any]:
        return self._inner.metadata

    def close(self) -> None:
        """Wait for queued writes to finish or log their failures, then stop the writer thread."""
        self._queue.put(None)
        self._writer_thread.join()

    def _drain_queue(self) -> None:
        while True:
            record = self._queue.get()
            try:
                if record is None:
                    return
                try:
                    write_dump_record(self._dump_dir, record)
                except Exception:
                    logger.exception("Failed to write MoT diagnostic dump for request %d.", record.request_index)
            finally:
                self._queue.task_done()
