"""Turn one measured LeRobot episode into native Optimist requests, without a transport."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import dataclasses
import math
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from optimist_core import prompt_style as _prompt_style

if TYPE_CHECKING:
    import torch

    from optimist_core import array_typing as at

# The released policies use the rig client's 17-frame camera window, including the current frame.
_WINDOW_S = 1.5
_PAST_FRAMES = 16
_FRAME_OFFSETS = np.arange(-_PAST_FRAMES, 0, dtype=np.float64) * (_WINDOW_S / _PAST_FRAMES)


@runtime_checkable
class _Settings(Protocol):
    @property
    def max_gap_s(self) -> float: ...


@dataclasses.dataclass(frozen=True)
class _Tick:
    time: float
    goal: tuple[str, str | None]
    composite: at.UInt8[np.ndarray, "height width 3"]
    state: at.Float[np.ndarray, "pose_dim=16"]


def _array(value: torch.Tensor | np.ndarray) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()


def _rgb(value: torch.Tensor | np.ndarray) -> at.UInt8[np.ndarray, "height width 3"]:
    image = _array(value)
    if image.ndim != 4 or image.shape[:2] != (1, 3) or not image.size:
        raise ValueError(f"Expected one RGB image [1, 3, H, W], got {image.shape}.")
    if image.dtype == np.float32:
        if not (image.min() >= 0 and image.max() <= 1):
            raise ValueError("Float RGB values must be finite and in [0, 1].")
        image = np.rint(image * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 or float32 RGB, got {image.dtype}.")
    return np.ascontiguousarray(image[0].transpose(1, 2, 0))


class ObservationHistory:
    """One episode of synchronized, batched camera and grasp-pose measurements.

    Append every tick, even during execution. A new goal changes the prompt but leaves the measured
    scene intact. The caller resets at episode boundaries. A bad clock invalidates the entire window.
    The maximum gap between ticks defaults to 0.2 seconds. LeRobot supplies its own config.max_gap_s.
    The native transforms depend on JAX and are imported only when constructing or using a history.
    """

    def __init__(self, metadata: Mapping[str, Any], config: _Settings | None = None) -> None:
        from optimist.policies import yam_policy
        from optimist_core import video_observation

        yam_policy.check_server_reads_gripper_poses(metadata)
        if metadata.get(yam_policy.ACTION_OUTPUTS_METADATA_KEY) is not None:
            raise ValueError("Optimist expects unified gripper actions.")
        if metadata.get("prompt_style") != dict(_prompt_style.NOW_NEXT_FLORA_V2.published):
            raise ValueError("Optimist requires a Now/Next prompt policy.")
        served = yam_policy.expert_history_from_server_metadata(metadata)
        if served.action_steps or served.state_row_seconds is None:
            raise ValueError("Optimist requires measured state history only.")
        (segment,) = metadata["expert_history_contract"]["segments"]
        if segment["row_order"] != "oldest_first" or served.state_sampler != "nearest":
            raise ValueError("Optimist requires nearest state samples in oldest-first order.")
        self._lags = served.state_row_seconds
        if max(self._lags) > _WINDOW_S + 1e-9:
            raise ValueError("State lags exceed the 1.5 s observation window.")
        self._geometry = video_observation.camera_crop_geometry_from_server_metadata(
            dict(metadata), crops_requested=True
        )
        self._gap = 0.2 if config is None else config.max_gap_s
        if not 0 < self._gap < math.inf:
            raise ValueError("max_gap_s must be finite and positive.")
        self._ticks: deque[_Tick] = deque()

    def reset(self) -> None:
        self._ticks.clear()

    @property
    def timestamp(self) -> float | None:
        return self._ticks[-1].time if self._ticks else None

    @property
    def goal(self) -> tuple[str, str | None] | None:
        return self._ticks[-1].goal if self._ticks else None

    @property
    def ready(self) -> bool:
        return bool(self._ticks) and self._ticks[0].time <= self._ticks[-1].time - _WINDOW_S

    def append(self, batch: Mapping[str, Any]) -> None:
        """Accept one measured tick. Store the cropped composite once, independently of caller buffers."""
        from optimist.policies import yam_policy

        stamp = _array(batch["timestamp"])
        if stamp.shape != (1,) or stamp.dtype not in (np.float32, np.float64) or not np.isfinite(stamp[0]):
            self.reset()
            raise ValueError("Expected one finite float32 or float64 observation timestamp in seconds.")
        now = float(stamp[0])
        # Match LeRobot's precision budget of one tenth of a 30 Hz interval, even for direct callers.
        if stamp.dtype == np.float32 and math.ldexp(1.0, math.frexp(now)[1] - 24) > 0.1 / 30:
            self.reset()
            raise ValueError("Insufficient float32 timestamp precision. Capture float64 or relative seconds.")
        previous = self.timestamp
        if previous is not None and (now <= previous or now - previous > self._gap + 1e-7):
            self.reset()
            raise ValueError(
                f"Observation timestamps must increase with gaps at most {self._gap}s: {previous} to {now}."
            )
        state = _array(batch["observation.state"])
        if state.shape != (1, 16) or state.dtype != np.float32:
            raise ValueError("Expected a float32 grasp pose [1, 16].")
        goal = (batch["task"][0], batch["next_task"][0] if "next_task" in batch else None)
        images = {role: _rgb(batch[f"observation.images.{role}"]) for role in yam_policy.CAMERA_KEYS}
        frame = yam_policy.build_composited_observation(
            images,
            state[0],
            _prompt_style.now_next_prompt(*goal),
            composite_size=(192, 768),
            tile_layout="row",
            camera_crop_scales=(0.65, 0.95, 0.95),
            camera_crop_geometry=self._geometry,
        )
        self._ticks.append(_Tick(now, goal, frame[yam_policy.COMPOSITE_KEY], state[0].copy()))
        # Keep the sample just before the oldest requested time. It can win a nearest-sample tie.
        while len(self._ticks) > 1 and self._ticks[1].time <= now - _WINDOW_S:
            self._ticks.popleft()

    def request(self) -> dict[str, Any]:
        """Assemble the current view and the two independently sampled histories on the same source clock."""
        from optimist.policies import yam_policy
        from optimist_core import past_samples

        if not self.ready:
            raise ValueError("Need 1.5 s of measured camera history before predicting an action chunk.")
        current = self._ticks[-1]
        times = np.array([tick.time for tick in self._ticks], dtype=np.float64)
        cameras = past_samples.nearest_sample_indices(times, current.time + _FRAME_OFFSETS)
        queries = current.time - np.asarray(self._lags, dtype=np.float64)
        poses = past_samples.nearest_sample_indices(times, queries)
        request = {
            "prompt": _prompt_style.now_next_prompt(*current.goal),
            "observation/state": current.state.copy(),
            yam_policy.COMPOSITE_KEY: current.composite.copy(),
            yam_policy.HISTORY_COMPOSITE_KEY: np.stack([self._ticks[i].composite for i in cameras]),
        }
        yam_policy.add_state_history(
            request,
            np.stack([self._ticks[i].state for i in poses]),
            self._lags,
            past_samples.before_start(queries, times[0]),
        )
        return request
