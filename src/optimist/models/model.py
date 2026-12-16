import dataclasses
import logging
import pathlib
from typing import Any, TypeVar

from flax import struct
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import torch

import optimist_core.array_typing as at

logger = logging.getLogger("optimist")

ArrayT = TypeVar("ArrayT", bound=jax.Array | torch.Tensor | np.ndarray)


# Data format
#
# Data transforms produce the model input as a nested dictionary which is later converted
# into `Observation` and `Actions` objects. See below.
#
# In the dictionary form, this data should look like:
# {
#     # Observation data.
#     "image": {
#         "base_0_rgb": (float32|uint8)[*b, h, w, 3],  # RGB image in [-1, 1] or [0, 255]
#         ...  # Additional camera views
#     },
#     "image_mask": {
#         "base_0_rgb": bool[*b],  # True if image is valid
#         ...  # Masks for additional views
#     },
#     "state": float32[*b, s],  # Low-dimensional robot state
#
#      # Actions data.
#      "actions": float32[*b ah ad]
# }
# where:
#   *b = batch dimensions
#   h,w = image height/width
#   s = state dimension
#   l = sequence length
#
@at.typecheck
@struct.dataclass
class Observation[ArrayT: jax.Array | torch.Tensor | np.ndarray]:
    """Holds observations, i.e., inputs to the model.

    See `Observation.from_dict` to see the expected dictionary form. This is the format
    that should be produced by the data transforms.
    """

    # Images, in [-1, 1] float32.
    images: dict[str, at.Float[ArrayT, "*b h w c"]]
    # Image masks, with same keys as images.
    image_masks: dict[str, at.Bool[ArrayT, "*b"]]
    # Low-dimensional robot state.
    state: at.Float[ArrayT, "*b s"]

    # Pre-computed text embeddings (for video prediction models).
    text_embeddings: at.Float[ArrayT, "*b t d"] | None = None
    # Required mask over `text_embeddings` (True = valid token), the cross-attention's `encoder_attention_mask`.
    text_embeddings_mask: at.Bool[ArrayT, "*b t"] | None = None
    # Optional negative text condition for classifier-free guidance.
    negative_text_embeddings: at.Float[ArrayT, "*b t d"] | None = None
    # Required mask over valid tokens whenever `negative_text_embeddings` is present.
    negative_text_embeddings_mask: at.Bool[ArrayT, "*b t"] | None = None
    # Per-latent prompts packed into `text_embeddings`: `latent_text_masks[..., k, :]` marks the rows of prompt
    # slot `k` (slot 0's mask equals `text_embeddings_mask`), and `latent_text_slots[..., i]` is the slot read by
    # video latent `i`, counting the observation latents before the prediction latents.
    latent_text_masks: at.Bool[ArrayT, "*b slots t"] | None = None
    latent_text_slots: at.Int[ArrayT, "*b latents"] | None = None

    # Raw composite video frames (for joint models that run the VAE encode
    # inside compute_loss/compute_value, e.g. JointVideoModel).
    # Shape: [*b, 3, T, H, W] in [-1, 1]. Kept separate from `images` because
    # `images` entries are 4D per-timestep frames, not 5D videos. The axis names
    # `vt/vh/vw` are distinct from `t/h/w` on the other fields so jaxtyping
    # does not force them to match the text-embedding or per-frame-image dims.
    observation_video: at.Float[ArrayT, "*b 3 vt vh vw"] | None = None

    # Pre-computed video latents (for training with latent views).
    # Shape: [*b, C, T, H, W] where T is window_size * num_cameras.
    # These latents are for forward-looking video prediction targets.
    video_latents: at.Float[ArrayT, "*b c_lat t_lat h_lat w_lat"] | None = None

    # Pre-computed observation latents (for conditioning on past or current observations).
    observation_latents: at.Float[ArrayT, "*b c_lat t_lat h_lat w_lat"] | None = None

    # Past unified states, in the row order of the experts' `StateHistoryLayout`, read by the experts' UMI proprio.
    state_history: at.Float[ArrayT, "*b history_steps s"] | None = None
    # True where a lag of `state_history` precedes the episode start, so its row repeats the episode's first frame.
    state_history_is_pad: at.Bool[ArrayT, "*b history_steps"] | None = None

    def __post_init__(self) -> None:
        for embeddings_name, mask_name in (
            ("text_embeddings", "text_embeddings_mask"),
            ("negative_text_embeddings", "negative_text_embeddings_mask"),
        ):
            embeddings = getattr(self, embeddings_name)
            mask = getattr(self, mask_name)
            if (embeddings is None) != (mask is None):
                raise ValueError(f"{embeddings_name} and {mask_name} must be provided together.")
            if embeddings is not None and mask.shape != embeddings.shape[:-1]:
                raise ValueError(
                    f"{mask_name} shape {mask.shape} must match {embeddings_name} token shape {embeddings.shape[:-1]}."
                )
        if (self.latent_text_masks is None) != (self.latent_text_slots is None):
            raise ValueError("latent_text_masks and latent_text_slots must be provided together.")
        if self.latent_text_masks is not None and self.text_embeddings is None:
            raise ValueError("Per-latent prompts require text_embeddings.")
        if self.state_history_is_pad is not None and self.state_history is None:
            raise ValueError("state_history_is_pad requires state_history.")

    @classmethod
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "Observation[ArrayT]":
        """This method defines the mapping between unstructured data (i.e., nested dict) to the structured Observation format."""
        if "state" not in data:
            raise ValueError("Observation data must contain 'state'.")

        # Handle images - may be missing for state-only models like MLP
        images = data.get("image", {})
        image_masks = data.get("image_mask", {})

        # If images are uint8, convert them to [-1, 1] float32.
        for key, img in images.items():
            if img.dtype == np.uint8:
                # [0, 255] -> [-1, 1]
                images[key] = img.astype(np.float32) / 127.5 - 1.0
            elif hasattr(img, "dtype") and img.dtype == torch.uint8:
                # [H, W, C] uint8 -> [C, H, W] float32 in [-1, 1]
                images[key] = img.to(torch.float32).permute(0, 3, 1, 2) / 127.5 - 1.0

        return cls(
            images=images,
            image_masks=image_masks,
            state=data["state"],
            text_embeddings=data.get("text_embeddings"),
            text_embeddings_mask=data.get("text_embeddings_mask"),
            negative_text_embeddings=data.get("negative_text_embeddings"),
            negative_text_embeddings_mask=data.get("negative_text_embeddings_mask"),
            latent_text_masks=data.get("latent_text_masks"),
            latent_text_slots=data.get("latent_text_slots"),
            observation_video=data.get("observation_video"),
            video_latents=data.get("video_latents"),
            observation_latents=data.get("observation_latents"),
            state_history=data.get("state_history"),
            state_history_is_pad=data.get("state_history_is_pad"),
        )

    def to_dict(self) -> at.PyTree[ArrayT]:
        """Convert the Observation to a nested dict."""
        result = dataclasses.asdict(self)
        result["image"] = result.pop("images")
        result["image_mask"] = result.pop("image_masks")
        return result


def repeat_observation(observation: Observation[jax.Array], repeats: int) -> Observation[jax.Array]:
    """Repeat each observation row contiguously along its leading batch axis."""
    if repeats < 1:
        raise ValueError(f"repeats must be positive, got {repeats}.")
    return jax.tree.map(lambda value: jnp.repeat(value, repeats, axis=0), observation)


# Defines the format of the actions. This field is included as "actions" inside the dictionary
# produced by the data transforms.
@struct.dataclass
class Actions:
    """Action data with optional masking for unified action spaces.

    Attributes:
        actions: Action tensor of shape [*batch, action_horizon, action_dim].
        action_mask: Optional boolean mask of shape [*batch, action_dim] indicating
            valid (non-padding) dimensions. True = valid, False = padding. Used when
            mapping different robot datasets to a unified action space.
    """

    actions: at.Float[ArrayT, "*b ah ad"]
    action_mask: at.Bool[ArrayT, "*b ad"] | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Actions":
        """Create Actions from a dictionary (e.g., batch output from data loader)."""
        return cls(
            actions=data["actions"],
            action_mask=data.get("action_mask"),
        )


def _normalize_param_path(path: tuple[Any, ...]) -> tuple[Any, ...]:
    """Convert digit-string path parts to ints so orbax's `"0"` and a pure dict's `0` compare equal."""
    return tuple(int(part) if isinstance(part, str) and part.isdigit() else part for part in path)


def restore_params(
    params_path: pathlib.Path | str,
    *,
    restore_type: type[np.ndarray] | type[jax.Array] = jax.Array,
    dtype: jnp.dtype | None = None,
    sharding: jax.sharding.Sharding | None = None,
    restore_reference: at.Params | None = None,
) -> at.Params:
    """Restores unstructured params PyTree from a checkpoint.

    This works with checkpoints saved with `save_state` during optimist training (see `training/checkpoints.py`) as
    well as pre-trained checkpoints released for optimist.

    Args:
        params_path: Local path or GCS URI for the checkpoint directory.
        restore_type: The type to restore the params as. Can be set to `np.ndarray` to load the params as a numpy array.
        dtype: The dtype to restore all params as. If not provided, will use the original dtype from the checkpoint.
        sharding: The sharding to use for the params. If not provided, the params will be replicated across all devices.
        restore_reference: Optional destination-shaped tree. When provided, only checkpoint leaves whose paths
            also exist in this tree are restored (paths are compared after stripping a trailing nnx `value` key
            and converting digit-string keys to ints); reference leaves absent from the checkpoint are skipped,
            and it is an error when nothing matches. This keeps unused checkpoint
            arrays out of host and device memory when the destination intentionally constructs only a backbone
            prefix.

    Returns:
        The restored params.
    """
    params_path = pathlib.Path(params_path).resolve() if not str(params_path).startswith("gs://") else params_path

    if restore_type is jax.Array and sharding is None:
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        item = {"params": metadata.item_metadata["params"]}
        if restore_reference is not None:
            flat_checkpoint = traverse_util.flatten_dict(item["params"])
            checkpoint_paths_by_normalized_path: dict[tuple[Any, ...], tuple[Any, ...]] = {}
            for checkpoint_path in flat_checkpoint:
                path_without_nnx_value = checkpoint_path[:-1] if checkpoint_path[-1] == "value" else checkpoint_path
                normalized_path = _normalize_param_path(path_without_nnx_value)
                if normalized_path in checkpoint_paths_by_normalized_path:
                    raise ValueError(f"Checkpoint contains ambiguous normalized parameter path {normalized_path}.")
                checkpoint_paths_by_normalized_path[normalized_path] = checkpoint_path

            selected_checkpoint_leaves = {}
            for reference_path in traverse_util.flatten_dict(restore_reference):
                checkpoint_path = checkpoint_paths_by_normalized_path.get(_normalize_param_path(reference_path))
                if checkpoint_path is not None:
                    selected_checkpoint_leaves[checkpoint_path] = flat_checkpoint[checkpoint_path]
            if not selected_checkpoint_leaves:
                raise ValueError("restore_reference does not match any checkpoint parameter paths.")
            item = {"params": traverse_util.unflatten_dict(selected_checkpoint_leaves)}

        params = ckptr.restore(
            params_path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=restore_type, dtype=dtype), item
                ),
                partial_restore=restore_reference is not None,
            ),
        )["params"]

    # If the params were saved with `save_state` during optimist training, every key path will end with "value", which is
    # added by `nnx.State`. We remove the "value" suffix here and always return what NNX calls a "pure dict".
    flat_params = traverse_util.flatten_dict(params)
    if all(kp[-1] == "value" for kp in flat_params):
        flat_params = {kp[:-1]: v for kp, v in flat_params.items()}
    return traverse_util.unflatten_dict(flat_params)
