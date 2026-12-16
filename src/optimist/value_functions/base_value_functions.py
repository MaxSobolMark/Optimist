"""Transitions and readout objectives for the joint video model."""

import abc
import dataclasses

from flax import struct
import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np

from optimist.models import model as _model
from optimist_core import array_typing as at


def _convert_images_to_float(images: dict) -> dict:
    """Convert uint8 images to float32 in [-1, 1] range."""
    result = {}
    for key, img in images.items():
        img_arr = jnp.asarray(img)
        if img_arr.dtype == np.uint8:
            # [0, 255] -> [-1, 1]
            result[key] = img_arr.astype(jnp.float32) / 127.5 - 1.0
        else:
            result[key] = img_arr
    return result


def _extract_latents_from_batch(
    batch: dict,
) -> tuple[jnp.ndarray | None, jnp.ndarray | None, jnp.ndarray | None]:
    """Extract latent arrays from a batch dictionary.

    Returns:
        Tuple of (video_latents, observation_latents, next_observation_latents).
    """
    video_latents = jnp.asarray(batch["video_latents"]) if "video_latents" in batch else None
    observation_latents = jnp.asarray(batch["observation_latents"]) if "observation_latents" in batch else None
    next_observation_latents = (
        jnp.asarray(batch["next_observation_latents"]) if "next_observation_latents" in batch else None
    )
    return video_latents, observation_latents, next_observation_latents


# Keys a loader running in rl_mode emits together; a BC loader emits none of them.
_RL_TRANSITION_BATCH_KEYS = ("next_state", "reward", "next_actions", "mc_return", "termination", "truncation")


def _batch_carries_value_target(batch: dict) -> bool:
    """Whether `batch` holds a value target, requiring every RL key rather than a subset.

    A partially populated batch means the loader and the repack mapping disagree, which would
    otherwise surface as a `None` field deep inside a loss, so it is rejected here.
    """
    present = [key for key in _RL_TRANSITION_BATCH_KEYS if key in batch]
    missing = [key for key in _RL_TRANSITION_BATCH_KEYS if key not in batch]
    if present and missing:
        raise ValueError(
            f"Batch carries a partial RL transition: present={present}, missing={missing}. "
            "A loader must emit every value-target key or none of them."
        )
    return bool(present)


def _extract_observations_from_batch(batch: dict) -> tuple[_model.Observation, _model.Observation | None]:
    """Extract observation and next_observation from a batch dictionary.

    Handles image conversion, mask extraction, and text embedding extraction.

    Args:
        batch: Dictionary containing state, next_state, and optional image/text fields.

    Returns:
        Tuple of (observation, next_observation).
    """
    # Extract images and convert uint8 to float32 in [-1, 1] range
    images = _convert_images_to_float(batch.get("image", {}))
    image_masks = {k: jnp.asarray(v) for k, v in batch.get("image_mask", {}).items()}
    next_images = _convert_images_to_float(batch.get("next_image", {}))
    next_image_masks = {k: jnp.asarray(v) for k, v in batch.get("next_image_mask", {}).items()}

    # Handle text embeddings for video-model-backed value functions
    text_embeddings = batch.get("text_embeddings")
    if text_embeddings is not None:
        text_embeddings = jnp.asarray(text_embeddings)
    # For next_text_embeddings, fall back to current text_embeddings if not provided
    # (text embeddings are typically the same within an episode)
    next_text_embeddings = batch.get("next_text_embeddings", batch.get("text_embeddings"))
    if next_text_embeddings is not None:
        next_text_embeddings = jnp.asarray(next_text_embeddings)
    text_embeddings_mask = batch.get("text_embeddings_mask")
    if text_embeddings_mask is not None:
        text_embeddings_mask = jnp.asarray(text_embeddings_mask)
    negative_text_embeddings = batch.get("negative_text_embeddings")
    if negative_text_embeddings is not None:
        negative_text_embeddings = jnp.asarray(negative_text_embeddings)
    negative_text_embeddings_mask = batch.get("negative_text_embeddings_mask")
    if negative_text_embeddings_mask is not None:
        negative_text_embeddings_mask = jnp.asarray(negative_text_embeddings_mask)
    next_negative_text_embeddings = batch.get("next_negative_text_embeddings", negative_text_embeddings)
    if next_negative_text_embeddings is not None:
        next_negative_text_embeddings = jnp.asarray(next_negative_text_embeddings)
    next_negative_text_embeddings_mask = batch.get("next_negative_text_embeddings_mask", negative_text_embeddings_mask)
    if next_negative_text_embeddings_mask is not None:
        next_negative_text_embeddings_mask = jnp.asarray(next_negative_text_embeddings_mask)
    next_text_embeddings_mask = batch.get("next_text_embeddings_mask", batch.get("text_embeddings_mask"))
    if next_text_embeddings_mask is not None:
        next_text_embeddings_mask = jnp.asarray(next_text_embeddings_mask)
    # Per-latent prompts describe the current clip only. The successor observation reads the packed
    # `text_embeddings` through `text_embeddings_mask`, i.e. only the start frame's prompt.
    latent_text_masks = batch.get("latent_text_masks")
    if latent_text_masks is not None:
        latent_text_masks = jnp.asarray(latent_text_masks)
    latent_text_slots = batch.get("latent_text_slots")
    if latent_text_slots is not None:
        latent_text_slots = jnp.asarray(latent_text_slots)

    observation_latents = batch.get("observation_latents")
    if observation_latents is not None:
        observation_latents = jnp.asarray(observation_latents)

    # Only the current observation carries a state history and its pad mask: the loader does not emit the successor's.
    state_history = batch.get("state_history")
    if state_history is not None:
        state_history = jnp.asarray(state_history)
    state_history_is_pad = batch.get("state_history_is_pad")
    if state_history_is_pad is not None:
        state_history_is_pad = jnp.asarray(state_history_is_pad, dtype=jnp.bool_)

    next_observation_latents = batch.get("next_observation_latents")
    if next_observation_latents is not None:
        next_observation_latents = jnp.asarray(next_observation_latents)

    observation_video = batch.get("observation_video")
    if observation_video is not None:
        observation_video = jnp.asarray(observation_video)
    next_observation_video = batch.get("next_observation_video")
    if next_observation_video is not None:
        next_observation_video = jnp.asarray(next_observation_video)

    observation = _model.Observation(
        images=images,
        image_masks=image_masks,
        state=jnp.asarray(batch["state"]),
        text_embeddings=text_embeddings,
        text_embeddings_mask=text_embeddings_mask,
        negative_text_embeddings=negative_text_embeddings,
        negative_text_embeddings_mask=negative_text_embeddings_mask,
        latent_text_masks=latent_text_masks,
        latent_text_slots=latent_text_slots,
        observation_video=observation_video,
        observation_latents=observation_latents,
        state_history=state_history,
        state_history_is_pad=state_history_is_pad,
    )
    if not _batch_carries_value_target(batch):
        return observation, None
    next_observation = _model.Observation(
        images=next_images,
        image_masks=next_image_masks,
        state=jnp.asarray(batch["next_state"]),
        text_embeddings=next_text_embeddings,
        text_embeddings_mask=next_text_embeddings_mask,
        negative_text_embeddings=next_negative_text_embeddings,
        negative_text_embeddings_mask=next_negative_text_embeddings_mask,
        observation_video=next_observation_video,
        observation_latents=next_observation_latents,
    )
    return observation, next_observation


@struct.dataclass
class Transition:
    """A transition (o, a, r, o', a') plus MC return for value function training.

    Different algorithms compute targets differently:
    - MC: target = mc_return
    - IQL on readouts: target = reward + discount**action_horizon * V(next_observation) when a valid successor exists

    Only termination removes the bootstrap contribution from a TD target. A truncated
    transition keeps its bootstrap although it has no real successor: loaders either reject
    it or mark it invalid, which keeps it out of the loss through `value_loss_mask`.

    Video prediction co-training accepts raw video fields or preencoded latent fields.
    """

    observation: _model.Observation
    action: at.Float[at.Array, "*b action_horizon action_dim"] | None = None
    action_mask: at.Bool[at.Array, "*b action_dim"] | None = None
    video_conditioning_actions: at.Float[at.Array, "*b video_action_horizon action_dim"] | None = None
    reward: at.Float[at.Array, "*b"] | None = None
    next_observation: _model.Observation | None = None
    next_action: at.Float[at.Array, "*b action_horizon action_dim"] | None = None
    mc_return: at.Float[at.Array, "*b"] | None = None
    termination: at.Bool[at.Array, "*b"] | None = None
    truncation: at.Bool[at.Array, "*b"] | None = None
    # False samples still train all non-value objectives in a joint model, but their per-example
    # value loss is zeroed before it is added to the joint loss.
    value_loss_mask: at.Bool[at.Array, "*b"] | None = None
    # Whether the transition's goal is a relabelled one, which its clip does not reach.
    goal_relabelled: at.Bool[at.Array, "*b"] | None = None
    # Prediction latents from a producer bundle, with one padding flag per latent frame.
    video_latents: at.Float[at.Array, "*b latent_channels prediction_latent_time latent_height latent_width"] | None = (
        None
    )
    video_latents_is_pad: at.Bool[at.Array, "*b prediction_latent_time"] | None = None

    # The latent queue provides these directly. For raw video the VAE builds them during the loss.
    observation_latents: (
        at.Float[at.Array, "*b latent_channels observation_latent_time latent_height latent_width"] | None
    ) = None
    next_observation_latents: (
        at.Float[at.Array, "*b latent_channels next_observation_latent_time latent_height latent_width"] | None
    ) = None

    # Composite video in [-1, 1] for training with in-model VAE encoding.
    observation_video: at.Float[at.Array, "*b 3 observation_time video_height video_width"] | None = None
    prediction_video: at.Float[at.Array, "*b 3 prediction_time video_height video_width"] | None = None
    next_observation_video: at.Float[at.Array, "*b 3 next_observation_time video_height video_width"] | None = None
    # Per-raw-frame pad mask for `prediction_video` — True where the frame is
    # past the episode end. Used by the video-loss reduction to skip padded
    # latent frames.
    image_is_pad: at.Bool[at.Array, "*b prediction_time"] | None = None
    # Per-sample presence of the prediction view's three camera slots, in `ImageViewConfig.camera_layout` order. A
    # slot without a recorded camera holds a gray tile (`ABSENT_CAMERA_GRAY`), which a model may hide
    # (`JointVideoModelConfig.mask_absent_cameras`). None means every camera is present.
    camera_present: at.Bool[at.Array, "*b 3"] | None = None
    # Per-sample presence of the two arms (left, right) of the unified bimanual space. An absent arm's state and
    # action inputs are zero and its action dimensions unscored; a model may also zero the inputs it derives from them
    # (`JointVideoModelConfig.mask_absent_arms`). None means both arms are present.
    arm_present: at.Bool[at.Array, "*b 2"] | None = None

    # True where an action repeats the final in-episode action for padding.
    action_is_pad: at.Bool[at.Array, "*b action_horizon"] | None = None

    # Normalized achieved-action steps before the current frame (oldest first), encoded like `action`, and True
    # where a step precedes the episode start. Read by flow experts conditioned on an action history.
    action_history: at.Float[at.Array, "*b history_steps action_dim"] | None = None
    action_history_is_pad: at.Bool[at.Array, "*b history_steps"] | None = None

    # Per-sample dataset fps.
    fps: at.Float[at.Array, "*b"] | None = None

    # Token embeddings precomputed by the joint model's forward pass, which value functions read in place of
    # computing features.

    # Token embedding the value head scores as the transition's Q: Q(s, a), or under `IQLReadoutValueFunction` the Q
    # expert's readout of the observation and the future video, which reads no action.
    action_value_token: at.Float[at.Array, "*b d"] | None = None

    # Readout tokens for IQL on a model's value experts (`IQLReadoutValueFunction`), from which its heads compute
    # V(s), the Polyak target's Q of the transition, and V(s') at the successor state.
    state_value_token: at.Float[at.Array, "*b d"] | None = None
    target_action_value_token: at.Float[at.Array, "*b d"] | None = None
    next_state_value_token: at.Float[at.Array, "*b d"] | None = None

    @classmethod
    def from_batch(cls, batch: dict) -> "Transition":
        """Create a Transition from a batch dictionary.

        Core value-learning fields are read directly. Supported optional
        observation, video, action-padding, and precomputed-feature fields are
        propagated when present.
        """
        observation, next_observation = _extract_observations_from_batch(batch)
        video_latents, observation_latents, next_observation_latents = _extract_latents_from_batch(batch)
        video_conditioning_actions = batch.get("video_conditioning_actions")
        if video_conditioning_actions is not None:
            video_conditioning_actions = jnp.asarray(video_conditioning_actions)

        observation_video = batch.get("observation_video")
        if observation_video is not None:
            observation_video = jnp.asarray(observation_video)
        prediction_video = batch.get("prediction_video")
        if prediction_video is not None:
            prediction_video = jnp.asarray(prediction_video)
        next_observation_video = batch.get("next_observation_video")
        if next_observation_video is not None:
            next_observation_video = jnp.asarray(next_observation_video)
        image_is_pad = batch.get("image_is_pad")
        if image_is_pad is not None:
            image_is_pad = jnp.asarray(image_is_pad)
        camera_present = batch.get("camera_present")
        if camera_present is not None:
            camera_present = jnp.asarray(camera_present, dtype=jnp.bool_)
        arm_present = batch.get("arm_present")
        if arm_present is not None:
            arm_present = jnp.asarray(arm_present, dtype=jnp.bool_)
        video_latents_is_pad = batch.get("video_latents_is_pad")
        if video_latents_is_pad is not None:
            video_latents_is_pad = jnp.asarray(video_latents_is_pad)
        action_is_pad = batch.get("action_is_pad")
        if action_is_pad is not None:
            action_is_pad = jnp.asarray(action_is_pad)
        action_history = batch.get("action_history")
        action_history_is_pad = batch.get("action_history_is_pad")
        if (action_history is None) != (action_history_is_pad is None):
            raise ValueError("action_history and action_history_is_pad must be provided together.")
        if action_history is not None:
            action_history = jnp.asarray(action_history)
            action_history_is_pad = jnp.asarray(action_history_is_pad, dtype=jnp.bool_)

        fps = batch.get("fps")
        if fps is not None:
            fps = jnp.asarray(fps, dtype=jnp.float32)
        value_loss_mask = batch.get("value_loss_mask")
        if value_loss_mask is not None:
            value_loss_mask = jnp.asarray(value_loss_mask, dtype=jnp.bool_)
        goal_relabelled = batch.get("goal_relabelled")
        if goal_relabelled is not None:
            goal_relabelled = jnp.asarray(goal_relabelled, dtype=jnp.bool_)

        # Extract pre-computed token embeddings if available
        action_value_token = batch.get("action_value_token")
        if action_value_token is not None:
            action_value_token = jnp.asarray(action_value_token)

        carries_value_target = _batch_carries_value_target(batch)
        return cls(
            observation=observation,
            action=jnp.asarray(batch["actions"]),
            action_mask=jnp.asarray(batch["action_mask"]) if "action_mask" in batch else None,
            video_conditioning_actions=video_conditioning_actions,
            reward=jnp.asarray(batch["reward"]) if carries_value_target else None,
            next_observation=next_observation,
            next_action=jnp.asarray(batch["next_actions"]) if carries_value_target else None,
            mc_return=jnp.asarray(batch["mc_return"]) if carries_value_target else None,
            termination=jnp.asarray(batch["termination"]) if carries_value_target else None,
            truncation=jnp.asarray(batch["truncation"]) if carries_value_target else None,
            value_loss_mask=value_loss_mask,
            goal_relabelled=goal_relabelled,
            video_latents=video_latents,
            video_latents_is_pad=video_latents_is_pad,
            observation_latents=observation_latents,
            next_observation_latents=next_observation_latents,
            observation_video=observation_video,
            prediction_video=prediction_video,
            next_observation_video=next_observation_video,
            image_is_pad=image_is_pad,
            camera_present=camera_present,
            arm_present=arm_present,
            action_is_pad=action_is_pad,
            action_history=action_history,
            action_history_is_pad=action_history_is_pad,
            fps=fps,
            action_value_token=action_value_token,
        )


def bootstrap_mask(transition: Transition) -> at.Float[at.Array, "*b"]:
    """Return 1 for TD successors to bootstrap from and 0 for termination.

    Truncation does not stop bootstrapping because it is not a terminal MDP state. A truncated
    transition has no real successor: loaders either reject it or mark it invalid, and the caller
    zeroes its loss through `value_loss_mask`.
    """
    assert transition.termination is not None
    return 1.0 - transition.termination.astype(jnp.float32)


@dataclasses.dataclass(frozen=True)
class BaseValueFunctionConfig(abc.ABC):
    """Construct value heads and the training objective for a joint model."""

    @abc.abstractmethod
    def create(self, rng: at.KeyArrayLike) -> "BaseValueFunction":
        """Create a new value function, initializing parameters."""


@dataclasses.dataclass
class BaseValueFunction(nnx.Module, abc.ABC):
    """Score readouts supplied by the joint model and train their heads."""

    @abc.abstractmethod
    def value_from_features(self, features: at.Float[at.Array, "*b d"]) -> at.Float[at.Array, "*b"]:
        """Return one online value per readout, preserving all leading dimensions."""

    @abc.abstractmethod
    def compute_loss(
        self,
        transition: Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        """Compute the loss for value function training.

        Each value function determines its targets: Monte-Carlo regression reads `transition.mc_return`, IQL on readouts
        bootstraps from the successor state's value.

        Args:
            transition: The transition (s, a, r, s', mc_return) with the model's readout tokens.
            train: Whether in training mode.
            rng: Random key for stochastic objectives.

        Returns:
            Tuple of:
            - Per-sample loss of shape [batch]
            - Dict of additional info to log (e.g., predicted values, TD errors)
        """

    def post_step_update(self) -> None:
        """Called after each training step.

        Override this method for operations that should happen after each
        gradient update, such as target network updates (Polyak averaging).

        Default implementation does nothing.
        """
