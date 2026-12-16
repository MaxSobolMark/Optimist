"""Optional one-episode bridge to the planner harness's read-only Debug view.

The run clock is the observation clock. A plan ID marks the interval being compared, never proof that
the predicted controls were sent. Missing camera ticks have no video index. Commanded states are unknown.
"""

from __future__ import annotations

from collections.abc import Mapping
import datetime as dt
import io
import json
from pathlib import Path
import re
from types import TracebackType
from typing import Any, Self

import numpy as np


class ReplayRecorder:
    """Pass as the policy recorder. Call observe after each policy tick, including warm-up."""

    def __init__(
        self,
        directory: Path,
        *,
        synthetic: bool,
        calibration_id: str | None = None,
        calibration_sha256: str | None = None,
    ) -> None:
        if not synthetic and not (calibration_id and calibration_sha256):
            raise ValueError("A recorded episode requires a calibration ID and digest.")
        self.directory = Path(directory).absolute()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.directory.name) or self.directory.name in {".", ".."}:
            raise ValueError("The console requires a trial name containing only letters, digits, '_', '-' or '.'.")
        self._rollout = self.directory / "rig"
        self._source = "synthetic" if synthetic else "recorded"
        self._settings = {
            "source": self._source,
            "offline_replay": True,
            "calibration_id": calibration_id,
            "calibration_sha256": calibration_sha256,
            "state_space": "bimanual_eef",
            "action_rate_hz": 30,
            "camera_crop_geometry": "tile_aspect",
            "request_format": {
                "composite_size": [192, 768],
                "source_frame_size": [360, 640],
                "camera_crop_scales": [0.65, 0.95, 0.95],
                "tile_layout": "row",
            },
        }
        self._trial = None
        self._valid_until = -np.inf
        self._awaiting_tick = False

    def __enter__(self) -> Self:
        from apps.planner_harness import config as _config
        from apps.planner_harness.rig_client import recording as _recording

        self.directory.mkdir(mode=0o700)
        self._started = dt.datetime.now(dt.UTC).isoformat()
        self._trial = _recording.TrialRecorder(
            self._rollout,
            "replay",
            state_dim=16,
            joint_actions=False,
            roles=_config.CAMERA_ROLES,
            video_fps=30,
            fetch_futures=False,
        )
        return self

    def __call__(
        self,
        *,
        plan_id: int,
        timestamp: float,
        valid_until: float,
        request: Mapping[str, Any],
        prediction: Mapping[str, Any],
    ) -> None:
        """Archive only the selected future. Unobserved alternatives have no frames or action estimates."""
        from PIL import Image

        from apps.planner_harness.rig_client import policy as _policy
        from apps.planner_harness.rig_client import recording as _recording
        from optimist_core import unified_state_action_spaces as _spaces

        trial = self._trial
        if trial is None or self._awaiting_tick or plan_id != len(trial.requests):
            raise ValueError("Expected one successive prediction per new plan in an open recording.")
        if not np.isfinite([timestamp, valid_until]).all() or not 0 < valid_until - timestamp <= 3.000001:
            raise ValueError("Invalid action validity window.")
        chosen = prediction["candidate_index"]
        scores = prediction["scores"]
        if scores is not None:
            scores = np.asarray(scores, dtype=np.float32)
            if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
                raise ValueError("Expected finite scores with one entry per candidate.")
        count = 1 if scores is None else len(scores)
        if chosen != (0 if scores is None else int(np.argmax(scores))):
            raise ValueError("Candidate index does not match the selected score.")
        actions = np.asarray(prediction["actions"], dtype=np.float32)
        if actions.shape != (90, 20) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite 90 by 20 action prediction.")
        future = np.asarray(prediction.get("future"))
        if future.dtype != np.uint8 or future.shape != (32, 192, 768, 3):
            raise ValueError("Recording requires a decoded 32-frame RGB future in the Optimist row layout.")
        state = np.asarray(request["observation/state"], dtype=np.float32)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("Invalid measured request pose.")
        prompt = request["prompt"]
        session = f"replay-{plan_id}"
        chunks = np.full((count, 90, 20), np.nan, dtype=np.float32)
        chunks[chosen] = actions
        futures = [[b""] * len(future) for _ in range(count)]
        for index, image in enumerate(future):
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format="JPEG", quality=90)
            futures[chosen][index] = buffer.getvalue()
        _recording.save_candidate_set(
            self._rollout / "rollout_replay_candidates" / f"req_{plan_id:04d}_r0.npz",
            _policy.Candidates(chunks, scores, session, futures),
            chosen=chosen,
            prompt=prompt,
        )
        trial.requests.append(
            _recording.RequestRecord(
                request_id=plan_id,
                episode=1,
                generation=0,
                send_tick=len(trial.ticks["tick"]),
                send_wall_time=timestamp,
                observation_time_s=timestamp,
                obs_state=state.copy(),
                obs_state_unified=_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D.apply_mapping_np(state[None])[0],
                history_offsets_s=[],
                history_capture_times_s=[],
                state_history=request.get("observation/state_history"),
                state_history_is_pad=request.get("observation/state_history_is_pad"),
                prompt=prompt,
                num_candidates=count,
                actions=actions.copy(),
                target_rate_hz=30,
                candidate_values=None if scores is None else scores.tolist(),
                chosen_index=chosen,
                session_id=session,
                accepted=True,
            )
        )
        trial.events.append(
            {
                "tick": len(trial.ticks["tick"]),
                "request_id": plan_id,
                "wall_time": timestamp,
                "valid_until": valid_until,
            }
        )
        self._valid_until = valid_until
        self._awaiting_tick = True

    def observe(self, *, timestamp: float, state: np.ndarray, images_rgb: Mapping[str, np.ndarray] | None) -> None:
        """Associate the measured sample with the current plan. Pass None for missing video."""
        from apps.planner_harness import config as _config
        from apps.planner_harness.rig_client import recording as _recording

        trial = self._trial
        if trial is None:
            raise RuntimeError("Open a replay recording before logging observations.")
        times = trial.ticks["observation_time_s"]
        if not np.isfinite(timestamp) or (times and timestamp <= times[-1]):
            raise ValueError("Observation timestamps must be finite and strictly increasing.")
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("Expected a finite measured 16-value state.")
        plan = trial.requests[-1] if trial.requests else None
        if self._awaiting_tick and (timestamp != plan.observation_time_s or not np.array_equal(plan.obs_state, state)):
            raise ValueError("Prediction and source observation disagree.")
        active = plan is not None and timestamp < self._valid_until
        video = -1
        if active and images_rgb is not None:
            panels = {}
            for role in _config.CAMERA_ROLES:
                frame = images_rgb[role]
                if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
                    raise ValueError(f"Expected a uint8 RGB frame for {role}.")
                panels[role] = frame.copy(order="C")
            video = trial.video.record(panels)
        trial.tick(
            tick=len(times),
            wall_time=timestamp,
            observation_time_s=timestamp,
            state=state.copy(),
            commanded=np.full(16, np.nan, np.float32),
            plan_id=plan.request_id if active else -1,
            plan_time_s=timestamp - plan.observation_time_s if active else np.nan,
            run_state=_recording.RUN_STATES["run" if active else "idle"],
            episode=1,
            video_frame_index=video,
        )
        self._awaiting_tick = False

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        trial, self._trial = self._trial, None
        trial.close(self._settings)
        if exc_type is not None:
            return
        if self._awaiting_tick or not trial.requests:
            raise ValueError("Recording has no complete prediction and observation pair.")
        # The live recorder logs write errors to keep a robot loop running. Offline, require its artifacts.
        prefix = self._rollout / "rollout_replay"
        for suffix in (".json", "_ticks.npz", "_requests.json", "_requests.npz"):
            if not Path(f"{prefix}{suffix}").stat().st_size:
                raise OSError(f"Empty recording artifact: {prefix}{suffix}")
        expected = sum(index >= 0 for index in trial.ticks["video_frame_index"])
        if trial.video.written != expected or (expected and not prefix.with_suffix(".mp4").stat().st_size):
            raise OSError("Incomplete replay video.")
        episode = self._rollout / "episodes/episode_001"
        episode.mkdir(parents=True)
        times = trial.ticks["observation_time_s"]
        meta = {"index": 1, "rollout": "replay", "start_tick": 0, "start_wall_s": times[0], "end_wall_s": times[-1]}
        (episode / "episode.json").write_text(json.dumps(meta))
        run = {
            "mode": "replay",
            "started": self._started,
            "instruction": f"Offline {self._source} observations. No predicted controls were executed.",
            "rig_rollout": str(self._rollout),
        }
        (self.directory / "run.json").write_text(json.dumps(run))
