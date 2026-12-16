"""What the data side reads of a model's config, so data factories and loaders build samples without the model code.

`ModelDataSpec` names every attribute the data factories, the loader and the catalog builders read: the timing of the
model's video and prompts, its text buffer, the history its experts read and the shapes of its inputs.
`video_prediction.joint.config.JointVideoModelConfig` provides all of them; a data factory's `create` takes any object
that does.
"""

from collections.abc import Mapping
from typing import Any, Literal, Protocol


class StateHistoryLayoutSpec(Protocol):
    """Where a state history's rows sit: their lags in row order, and that order."""

    @property
    def row_lags(self) -> tuple[float, ...]: ...

    @property
    def row_order(self) -> Literal["most_recent_first", "oldest_first"]: ...

    @property
    def sampler(self) -> object:
        """How a client samples its recorded ticks into the rows (`past_samples.StateHistorySampler`)."""
        ...


class StateHistoryReadSpec(Protocol):
    @property
    def layout(self) -> StateHistoryLayoutSpec: ...


class ActionHistoryReadSpec(Protocol):
    @property
    def steps(self) -> int: ...


class ExpertHistoryReadSpec(Protocol):
    """The past an action expert reads: a state history, executed actions, both or neither (None)."""

    @property
    def state(self) -> StateHistoryReadSpec | None: ...

    @property
    def action(self) -> ActionHistoryReadSpec | None: ...


class BackboneReadSpec(Protocol):
    @property
    def action_steps_per_second(self) -> float: ...


class ModelDataSpec(Protocol):
    """The model's side of the data contract."""

    @property
    def action_horizon(self) -> int: ...

    @property
    def predict_actions(self) -> bool: ...

    @property
    def pixel_height(self) -> int: ...

    @property
    def pixel_width(self) -> int: ...

    @property
    def image_view_offsets(self) -> dict[str, tuple[float, ...]]: ...

    @property
    def num_obs_latents(self) -> int: ...

    @property
    def latent_covered_offsets(self) -> tuple[tuple[float, ...], ...]: ...

    @property
    def latent_prompt_frame_offsets(self) -> tuple[tuple[float, ...], ...]: ...

    @property
    def text_seq_len(self) -> int: ...

    @property
    def num_latent_text_slots(self) -> int | None: ...

    @property
    def latent_text_prompts_per_sample(self) -> int | None: ...

    @property
    def latent_text_history_prompts(self) -> bool: ...

    @property
    def backbone(self) -> BackboneReadSpec: ...

    @property
    def expert_history(self) -> ExpertHistoryReadSpec: ...

    @property
    def expert_state_history_contract(self) -> dict[str, object] | None: ...

    @property
    def expert_state_history_pad_key(self) -> str | None: ...

    @property
    def expert_projected_gravity_conditioning(self) -> bool: ...

    @property
    def expert_relative_gripper_pose_conditioning(self) -> bool: ...

    @property
    def raw_video_input_dtype(self) -> Literal["float32", "bfloat16"] | None:
        """The dtype the data pipeline casts raw video to for the model's online VAE encode."""
        ...

    def inputs_spec(self, *, batch_size: int = 1) -> Mapping[str, Any]:
        """The shapes and dtypes of a batch of `batch_size` model inputs."""
        ...
