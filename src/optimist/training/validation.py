"""Validation plots, videos, and sampling diagnostics for model training."""

from collections.abc import Callable, Iterable, Sequence
import dataclasses
import logging
import math
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, cast

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import wandb

import optimist.models.model as _model
import optimist.training.config as _config
import optimist.training.logging_utils as _logging_utils
import optimist.training.time_utils as _time_utils
import optimist.training.utils as training_utils
import optimist.value_functions.base_value_functions as _value_fn
import optimist_core.array_typing as at
from optimist_data import lerobot_loader as _lerobot_loader

if TYPE_CHECKING:
    import optimist.video_prediction.joint.model as _joint_model

_VALUE_VALIDATION_MAX_TRAJECTORY_FRAMES = 3600


class _TrainingLossModel(Protocol):
    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool,
        rng: at.KeyArrayLike,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, Any]]: ...


def value_decode_stride(config: _config.TrainConfig) -> _lerobot_loader.TrajectoryDecodeStride:
    """Build the decode-time cap and stride used by full-trajectory value validation.

    Applying these limits while decoding prevents validation from materializing frames that its
    plots would immediately discard. The resulting trajectories must not be strided again later.
    """
    return _lerobot_loader.TrajectoryDecodeStride(
        max_trajectory_frames=_VALUE_VALIDATION_MAX_TRAJECTORY_FRAMES,
        prediction_stride=config.val_prediction_stride,
        long_trajectory_threshold=config.val_long_trajectory_threshold,
        long_trajectory_stride=config.val_long_trajectory_stride,
    )


def video_validation_playback_fps(model_config: Any) -> float:
    """Choose a playback rate whose predicted frames span their configured time window.

    Models without `prediction_video_offsets` play at their `validation_fps` (default 8).
    """
    prediction_offsets = tuple(getattr(model_config, "prediction_video_offsets", ()))
    if not prediction_offsets:
        playback_fps = float(getattr(model_config, "validation_fps", 8))
    else:
        num_frames = int(getattr(model_config, "pred_num_frames", len(prediction_offsets)))
        if len(prediction_offsets) != num_frames:
            raise ValueError(
                f"prediction_video_offsets has {len(prediction_offsets)} entries, but pred_num_frames={num_frames}."
            )
        prediction_window_seconds = float(prediction_offsets[-1])
        if not math.isfinite(prediction_window_seconds) or prediction_window_seconds <= 0:
            raise ValueError(f"Prediction window must be positive and finite, got {prediction_window_seconds}.")
        playback_fps = num_frames / prediction_window_seconds
    if not math.isfinite(playback_fps) or playback_fps <= 0:
        raise ValueError(f"Video validation playback FPS must be positive and finite, got {playback_fps}.")
    return playback_fps


def load_reference_action_overrides(
    config: _config.TrainConfig,
    *,
    action_horizon: int,
) -> tuple[at.Float[np.ndarray, "1 action_horizon action_dim"], ...] | None:
    """Load and deterministically shuffle video-validation action chunks from a reference config."""
    reference_config_name = config.video_validation_action_reference_config_name
    if reference_config_name is None:
        return None
    if config.video_validation_actions_from_action_expert:
        raise ValueError(
            "video_validation_action_reference_config_name and "
            "video_validation_actions_from_action_expert are mutually exclusive."
        )

    reference_config = _config.get_config(reference_config_name)
    reference_data_config = reference_config.data.create(
        config.assets_dirs,
        config.model,
    )
    reference_set = _lerobot_loader.build_validation_datasets(
        reference_data_config,
        action_horizon=action_horizon,
        num_trajectories=config.video_validation_action_reference_num_trajectories,
        mode="video_only",
    )
    if reference_set.video_samples is None:
        raise ValueError(f"Reference config {reference_config_name!r} does not produce video validation samples.")

    reference_actions = [
        np.asarray(reference_sample["actions"], dtype=np.float32) for reference_sample in reference_set.video_samples
    ]
    permutation = np.random.default_rng(config.seed).permutation(len(reference_actions))
    action_overrides = tuple(reference_actions[index] for index in permutation)
    logging.info(
        "Loaded %d deterministically shuffled action chunks from %s",
        len(action_overrides),
        reference_config_name,
    )
    return action_overrides


def validation_action_clip_bounds(
    config: _config.TrainConfig,
    data_factory: _config.DataConfigFactory,
) -> tuple[float, float] | None:
    """Return normalized action bounds when validation clipping is enabled."""
    if not config.video_validation_clip_actions:
        return None
    clip_bounds = getattr(data_factory, "clip_normalized_bounds", None)
    if clip_bounds is None or "actions" not in clip_bounds:
        raise ValueError("video_validation_clip_actions requires normalized action clip bounds on the data config.")
    return clip_bounds["actions"]


def compile_training_loss_evaluation_step(
    model_def: nnx.GraphDef[nnx.Module],
    *,
    params_sharding: at.PyTree,
    data_sharding: jax.sharding.NamedSharding,
    replicated_sharding: jax.sharding.NamedSharding,
) -> Callable[[nnx.State, dict[str, Any], at.KeyArrayLike], dict[str, at.Array]]:
    """Compile training-style loss evaluation over restored model parameters.

    The returned callable closes over `model_def` and accepts only restored parameters, a prepared
    batch, and an RNG key as runtime inputs.
    """

    def _training_loss_evaluation_step(
        params: nnx.State,
        batch: dict[str, Any],
        rng: at.KeyArrayLike,
    ) -> dict[str, at.Array]:
        model = cast(_TrainingLossModel, nnx.merge(model_def, params))
        transition = _value_fn.Transition.from_batch(batch)
        per_sample_loss, model_info = model.compute_loss(transition, train=False, rng=rng)
        return {"loss": jnp.mean(per_sample_loss), **model_info}

    return jax.jit(
        _training_loss_evaluation_step,
        in_shardings=(params_sharding, data_sharding, replicated_sharding),
        out_shardings=replicated_sharding,
    )


def evaluate_training_loss_batches(
    *,
    training_loss_step: Callable[[nnx.State, dict[str, Any], at.KeyArrayLike], dict[str, at.Array]],
    critic_params: nnx.State,
    data_loader: _lerobot_loader.DataLoader[Any],
    num_batches: int,
    rng: at.KeyArrayLike,
    prepare_batch: Callable[[Any], dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Average training-style loss metrics over exactly `num_batches` validation batches.

    Every successfully evaluated batch is acknowledged. The iterator is closed on success or
    failure; the caller retains ownership of the loader itself.
    """
    if num_batches <= 0:
        raise ValueError(f"num_batches must be positive, got {num_batches}")

    metric_sums: dict[str, np.ndarray] = {}
    data_iterator = iter(data_loader)
    try:
        for _ in range(num_batches):
            rng, batch_rng = jax.random.split(rng)
            batch = prepare_batch(next(data_iterator))
            batch_metrics = jax.device_get(training_loss_step(critic_params, batch, batch_rng))
            for key, value in batch_metrics.items():
                metric_sums[key] = metric_sums.get(key, np.zeros_like(value)) + np.asarray(value)
            data_loader.acknowledge_consumed_batch()
    finally:
        close = getattr(data_iterator, "close", None)
        if close is not None:
            close()

    return {key: value / num_batches for key, value in metric_sums.items()}


def _is_numeric(value: Any) -> bool:
    """Reject NumPy dtypes that JAX cannot represent as arrays.

    Non-array leaves pass through because callers may operate on other
    sliceable numeric containers.
    """
    if not isinstance(value, np.ndarray):
        return True
    return value.dtype.kind not in {"O", "U", "S", "M", "m"}


def _to_display_uint8(image: np.ndarray) -> np.ndarray:
    """Convert one camera image to uint8 for display.

    Uint8 pixels pass through unchanged. Floating-point pixels must follow the
    optimist `[-1, 1]` convention and are linearly mapped to `[0, 255]`.

    Other floating-point ranges are rejected because their normalization
    convention is ambiguous.
    """
    assert isinstance(image, np.ndarray)
    if image.dtype == np.uint8:
        return image
    assert np.issubdtype(image.dtype, np.floating)
    assert image.min() >= -1.0 - 1e-3
    assert image.max() <= 1.0 + 1e-3
    return ((image + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def _decode_per_timestep_prompts(prompt_data: Any, trajectory_length: int) -> list[str] | None:
    """Decode a trajectory's prompt field into a per-timestep list of strings.

    Accepts a single str/bytes (broadcast to every timestep), a 0-d ndarray
    (broadcast), an n-d ndarray (per-timestep), or any other iterable of
    str/bytes/objects with `.item()`.
    """
    if prompt_data is None:
        return None

    def _to_str(prompt: Any) -> str:
        if isinstance(prompt, bytes):
            return prompt.decode()
        if hasattr(prompt, "item"):
            value = prompt.item()
            return value.decode() if isinstance(value, bytes) else str(value)
        return str(prompt)

    if isinstance(prompt_data, str | bytes):
        return [_to_str(prompt_data)] * trajectory_length
    if isinstance(prompt_data, np.ndarray) and prompt_data.ndim == 0:
        return [_to_str(prompt_data)] * trajectory_length
    return [_to_str(prompt) for prompt in prompt_data]


# =============================================================================
# Validation Plotting
# =============================================================================


def extract_frame_images_and_prompts(
    traj: dict[str, Any],
) -> tuple[list[list[np.ndarray]] | None, list[str] | None, list[str]]:
    """Extract frame images and prompts from a trajectory.

    Args:
        traj: Trajectory dict containing image and prompt fields.

    Returns:
        Tuple of:
        - frame_images: Per-timestep lists of `[height, width, channels]`
          camera arrays, or None if no images are available.
        - prompts: List of prompt strings per timestep, or None if no prompts.
        - camera_names: List of camera key names (for labeling in video).
    """
    image_dict = traj.get("image", {})
    traj_len = len(traj["mc_return"])
    frame_images: list[list[np.ndarray]] = []
    camera_keys: list[str] = []

    if image_dict:
        camera_keys = sorted(image_dict.keys())
        frame_images = [[_to_display_uint8(image_dict[key][t]) for key in camera_keys] for t in range(traj_len)]
    else:
        # Image-view configs (e.g. joint video models) don't populate `traj["image"]`;
        # they emit a `[T_traj, 3, T_obs, H, W]` composite tile under
        # `observation_video`. Treat the most recent obs frame as a single
        # "camera" so the value-plot path can still render a video.
        obs_video = traj.get("observation_video")
        if obs_video is None:
            return None, None, []
        obs_video = np.asarray(obs_video)
        if obs_video.ndim != 5 or obs_video.shape[1] != 3:
            return None, None, []
        for t in range(traj_len):
            composite_t = _logging_utils.composite_video_to_uint8_thwc(obs_video[t])  # [T_obs, H, W, 3]
            frame_images.append([composite_t[-1]])
        camera_keys = ["observation_video"]

    prompts = _decode_per_timestep_prompts(traj.get("prompt"), traj_len)
    return frame_images, prompts, camera_keys


@dataclasses.dataclass(frozen=True)
class ValueCurve:
    """A predicted-value curve to overlay on the value-vs-timestep plot.

    When `mc_mse` is set it is appended to the legend label as `(MSE=…)`, so the
    per-trajectory mean-squared error against the MC return is visible in the
    rendered video frame itself, not only as a separate wandb scalar.
    """

    label: str
    values: list[float]
    color: str
    linestyle: str = "--"
    alpha: float = 1.0
    mc_mse: float | None = None

    def legend_label(self) -> str:
        return self.label if self.mc_mse is None else f"{self.label} (MSE={self.mc_mse:.4f})"


def _render_value_frames(
    mc_returns: list[float],
    value_curves: list[ValueCurve],
    *,
    frame_images: list[list[np.ndarray]],
    camera_names: list[str],
    title_prefix: str,
    prompts: list[str] | None = None,
    opposite_prompts: list[str] | None = None,
    fps: int = 10,
    source_fps: int = 30,
) -> np.ndarray:
    """Render the camera-grid + value-plot video; return `[T, H, W, 3]` uint8 frames.

    Plots the MC return and every predicted-value curve on one axis, with a red
    vertical line tracking the current timestep. Single- and multi-curve videos
    share this renderer.

    Layout:
    - Left column: grid of camera views (arranged to fill available space)
    - Right side: value plot with vertical line indicating current timestep
    - Bottom: current text prompt (if provided)
    """
    num_timesteps = len(mc_returns)
    timesteps = np.arange(num_timesteps)
    num_cameras = len(camera_names)

    # Step `frame_skip` source frames per emitted output frame
    # (e.g. 30 fps source rendered at 5 fps → decimate by 6).
    frame_skip = max(1, source_fps // fps)

    camera_grid_rows = math.ceil(math.sqrt(num_cameras))
    camera_grid_cols = math.ceil(num_cameras / camera_grid_rows)

    has_prompts = prompts is not None and len(prompts) == num_timesteps

    fig = plt.figure(figsize=(16, 10))

    if has_prompts:
        gs = fig.add_gridspec(2, 2, height_ratios=[4, 1], width_ratios=[1, 1], hspace=0.15, wspace=0.1)
        gs_cameras = gs[0, 0].subgridspec(camera_grid_rows, camera_grid_cols, hspace=0.05, wspace=0.05)
        ax_val = fig.add_subplot(gs[0, 1])
        ax_prompt = fig.add_subplot(gs[1, :])
        ax_prompt.axis("off")
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.1)
        gs_cameras = gs[0].subgridspec(camera_grid_rows, camera_grid_cols, hspace=0.05, wspace=0.05)
        ax_val = fig.add_subplot(gs[1])
        ax_prompt = None

    camera_axes = []
    for row_index in range(camera_grid_rows):
        for column_index in range(camera_grid_cols):
            camera_index = row_index * camera_grid_cols + column_index
            if camera_index < num_cameras:
                camera_axis = fig.add_subplot(gs_cameras[row_index, column_index])
                camera_axis.axis("off")
                camera_axes.append(camera_axis)

    video_frames = []

    for timestep in range(0, num_timesteps, frame_skip):
        for camera_axis in camera_axes:
            camera_axis.clear()
            camera_axis.axis("off")
        ax_val.clear()
        if ax_prompt is not None:
            ax_prompt.clear()
            ax_prompt.axis("off")

        for camera_index, camera_axis in enumerate(camera_axes):
            if camera_index < len(frame_images[timestep]):
                camera_axis.imshow(frame_images[timestep][camera_index])
                name = camera_names[camera_index].replace("_rgb", "").replace("_", " ").title()
                camera_axis.set_title(name, fontsize=10, pad=2)
            camera_axis.axis("off")

        ax_val.plot(timesteps, mc_returns, label="MC Returns", color="blue", linewidth=2)
        for curve in value_curves:
            ax_val.plot(
                timesteps,
                curve.values,
                label=curve.legend_label(),
                color=curve.color,
                linewidth=2,
                linestyle=curve.linestyle,
                alpha=curve.alpha,
            )
        ax_val.axvline(x=timestep, color="red", linewidth=2, alpha=0.8)
        ax_val.set_xlabel("Timestep", fontsize=12)
        ax_val.set_ylabel("Value", fontsize=12)
        ax_val.set_title(f"{title_prefix} (t={timestep}/{num_timesteps - 1})", fontsize=14)
        ax_val.legend(fontsize=10, loc="upper right")
        ax_val.grid(visible=True, alpha=0.3)

        if ax_prompt is not None and prompts is not None:
            current_prompt = prompts[timestep] if timestep < len(prompts) else ""
            prompt_text = f"Prompt: {current_prompt}"
            if opposite_prompts is not None:
                current_opposite = opposite_prompts[timestep] if timestep < len(opposite_prompts) else ""
                prompt_text += f"\nOpposite: {current_opposite}"
            ax_prompt.text(
                0.5,
                0.5,
                prompt_text,
                ha="center",
                va="center",
                fontsize=12,
                wrap=True,
                transform=ax_prompt.transAxes,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "lightgray", "alpha": 0.5},
            )

        fig.canvas.draw()
        width, height = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        video_frames.append(frame.copy())

    plt.close(fig)
    return np.stack(video_frames)


def _create_value_video(
    mc_returns: list[float],
    predicted_values: list[float],
    episode_idx: int,
    step: int,
    frame_images: list[list[np.ndarray]],
    camera_names: list[str],
    prompts: list[str] | None = None,
    fps: int = 10,
    source_fps: int = 30,
    opposite_predicted_values: list[float] | None = None,
    opposite_prompts: list[str] | None = None,
    random_predicted_values: list[float] | None = None,
    mc_mse: float | None = None,
) -> wandb.Video:
    """Single-model value video: MC return vs predicted value (+ optional overlays).

    `mc_mse`, when provided, is shown next to the predicted-value curve in the
    legend. `opposite_predicted_values` (opposite-prompt) and
    `random_predicted_values` (random-action Q) are drawn as extra overlay curves.
    """
    curves = [ValueCurve("Predicted Value", predicted_values, "orange", "--", mc_mse=mc_mse)]
    if opposite_predicted_values is not None:
        curves.append(ValueCurve("Opposite Predicted", opposite_predicted_values, "green", ":"))
    if random_predicted_values is not None:
        curves.append(ValueCurve("Random Actions", random_predicted_values, "purple", "-.", alpha=0.1))
    frames = _render_value_frames(
        mc_returns,
        curves,
        frame_images=frame_images,
        camera_names=camera_names,
        title_prefix=f"Episode {episode_idx} - Step {step}",
        prompts=prompts,
        opposite_prompts=opposite_prompts,
        fps=fps,
        source_fps=source_fps,
    )
    return wandb.Video(frames.transpose(0, 3, 1, 2), fps=fps, format="mp4")


def create_value_plot(
    mc_returns: list[float],
    predicted_values: list[float],
    episode_idx: int,
    step: int,
    *,
    frame_images: list[list[np.ndarray]] | None = None,
    camera_names: list[str] | None = None,
    prompts: list[str] | None = None,
    fps: int = 10,
    source_fps: int = 30,
    opposite_predicted_values: list[float] | None = None,
    opposite_prompts: list[str] | None = None,
    random_predicted_values: list[float] | None = None,
    mc_mse: float | None = None,
) -> wandb.Image | wandb.Video:
    """Create a matplotlib plot or video comparing MC returns vs predicted values.

    If frame_images is provided, creates a video with camera views and synced value plot.
    Otherwise, creates a static image plot.

    Args:
        mc_returns: List of MC return values.
        predicted_values: List of predicted values.
        episode_idx: Episode index for title.
        step: Training step for title.
        frame_images: Optional list of camera image lists per timestep.
        camera_names: Optional list of camera key names.
        prompts: Optional list of prompt strings per timestep.
        fps: Frame rate for video output.
        source_fps: Frame rate of source data. Used to subsample frames for faster rendering.
        opposite_predicted_values: Optional list of predicted values using opposite prompt.
        opposite_prompts: Optional list of opposite prompt strings per timestep (for display).
        random_predicted_values: Optional list of predicted values using random actions.
        mc_mse: Optional per-trajectory MC-MSE shown next to the predicted-value legend entry.

    Returns:
        wandb.Image or wandb.Video depending on whether frame_images is provided.
    """
    if frame_images is not None and len(frame_images) == len(mc_returns):
        return _create_value_video(
            mc_returns=mc_returns,
            predicted_values=predicted_values,
            episode_idx=episode_idx,
            step=step,
            frame_images=frame_images,
            camera_names=camera_names or [],
            prompts=prompts,
            fps=fps,
            source_fps=source_fps,
            opposite_predicted_values=opposite_predicted_values,
            opposite_prompts=opposite_prompts,
            random_predicted_values=random_predicted_values,
            mc_mse=mc_mse,
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    timesteps = np.arange(len(mc_returns))

    predicted_label = "Predicted Value" if mc_mse is None else f"Predicted Value (MSE={mc_mse:.4f})"
    ax.plot(timesteps, mc_returns, label="MC Returns", color="blue", linewidth=2)
    ax.plot(
        timesteps,
        predicted_values,
        label=predicted_label,
        color="orange",
        linewidth=2,
        linestyle="--",
    )
    if opposite_predicted_values is not None:
        ax.plot(
            timesteps,
            opposite_predicted_values,
            label="Opposite Predicted",
            color="green",
            linewidth=2,
            linestyle=":",
        )
    if random_predicted_values is not None:
        ax.plot(
            timesteps,
            random_predicted_values,
            label="Random Actions",
            color="purple",
            linewidth=2,
            linestyle="-.",
            alpha=0.1,
        )

    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("Value", fontsize=12)
    ax.set_title(f"Episode {episode_idx} - Step {step}", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(visible=True, alpha=0.3)

    plt.tight_layout()
    img = wandb.Image(fig)
    plt.close(fig)
    return img


def _pad_to_length(traj: dict[str, Any], target_length: int) -> tuple[dict[str, Any], int]:
    """Pad trajectory arrays along the first axis to `target_length`.

    Returns the padded trajectory and the original (unpadded) length.
    """
    original_len = len(traj["mc_return"])
    if target_length < original_len:
        raise ValueError(f"target_length ({target_length}) must be >= original_len ({original_len})")
    if target_length == original_len:
        return traj, original_len

    def _pad(x: Any) -> Any:
        if not isinstance(x, np.ndarray):
            return x
        pad_widths = [(0, target_length - original_len)] + [(0, 0)] * (x.ndim - 1)
        return np.pad(x, pad_widths)

    return jax.tree.map(_pad, traj, is_leaf=lambda x: isinstance(x, np.ndarray)), original_len


def _teacher_forced_future_video_latents(
    model: "_joint_model.JointVideoModel",
    observation: _model.Observation,
    prediction_video: at.Float[at.Array, "*b 3 t h w"] | None,
    video_latents: at.Float[at.Array, "*b c t h w"] | None,
) -> at.Float[at.Array, "*b c t h w"] | None:
    """Resolve the `future_video_latents` a `"dataset_t0"` forward pass requires, or `None` otherwise.

    Shared by every validation-time diagnostic that forwards through a model whose
    `expert_video_conditioning` may be `"dataset_t0"`: under that mode, the generation pipeline that
    would produce `future_video_latents` at inference time is out of scope for a training-time
    diagnostic, so this prefers the trajectory's precomputed `video_latents` (a latent-queue bundle)
    when present, and otherwise VAE-encodes the trajectory's own `prediction_video` — the same
    encode training runs — rather than leaving the call to crash. Mirrors
    `_expert_conditioning_latents`'s identical precomputed-vs-encode branch. Under `"none"` and
    `"noise_tmax"` this returns `None`, since those modes consume no external futures (`"noise_tmax"`
    already draws its own conditioning noise from the `rng` every caller here threads through).
    """
    conditioning_mode = getattr(getattr(model, "config", None), "expert_video_conditioning", "none")
    if conditioning_mode != "dataset_t0":
        return None
    if video_latents is not None:
        return video_latents
    if prediction_video is None or observation.observation_video is None:
        raise ValueError(
            "expert_video_conditioning='dataset_t0' requires the validation trajectory to carry "
            "either a precomputed 'video_latents' (a latent-queue bundle) or both "
            "'observation_video' and 'prediction_video' so this forward pass can teacher-force the "
            "dataset's own future frames into the model's video-token slot; got video_latents=None, "
            f"observation_video={'present' if observation.observation_video is not None else None}, "
            f"prediction_video={'present' if prediction_video is not None else None}. Check the data "
            "config's image_views for this model."
        )
    return model.encode_prediction_video_latents(observation.observation_video, prediction_video)


@nnx.jit
def _compute_value(
    model: "_joint_model.JointVideoModel",
    observation: _model.Observation,
    action: at.Float[at.Array, "*b ad"] | None,
    rng: at.KeyArrayLike | None = None,
    prediction_video: at.Float[at.Array, "*b 3 t h w"] | None = None,
    video_latents: at.Float[at.Array, "*b c t h w"] | None = None,
    camera_present: at.Bool[at.Array, "*b 3"] | None = None,
) -> at.Float[at.Array, "*b"]:
    """One validation batch's Q(s, a) (or V(s)), dispatching on the model's video-conditioning mode.

    Mirrors `action_generation_metrics_step`'s teacher-forcing of the dataset futures for the
    action-generation diagnostic — both resolve `future_video_latents` via
    `_teacher_forced_future_video_latents`. Under `"none"` this is byte-identical to a direct
    `model.compute_value(observation, action, rng=rng)` call.
    """
    future_video_latents = _teacher_forced_future_video_latents(model, observation, prediction_video, video_latents)
    conditioning = {}
    if future_video_latents is not None:
        conditioning["future_video_latents"] = future_video_latents
    if camera_present is not None:
        conditioning["camera_present"] = camera_present
    return model.compute_value(observation, action, rng=rng, **conditioning)


def _shard_batch(
    batch: dict[str, Any],
    sharding: jax.sharding.NamedSharding,
) -> dict[str, Any]:
    """Filter non-numeric fields and build globally sharded arrays from the batch.

    Every process passes the full batch (validation trajectories are loaded
    host-identically) with an explicit `global_shape`, so
    `make_array_from_process_local_data` treats the input as the target global
    array and each device picks up its slice by global index. Slicing a
    per-process block up front instead would silently permute the batch whenever
    the mesh's flattened device order is not process-contiguous: local data is
    mapped to each process's *sorted* addressable slices, not to a contiguous
    block at `process_index * local_size`.
    """
    numeric_batch = {k: v for k, v in batch.items() if _is_numeric(v)}
    return jax.tree.map(lambda x: jax.make_array_from_process_local_data(sharding, x, x.shape), numeric_batch)


def predict_values_for_trajectory(
    model: "_joint_model.JointVideoModel",
    traj: dict[str, Any],
    *,
    data_sharding: jax.sharding.NamedSharding | None,
    val_batch_size: int,
    override_text_embeddings: np.ndarray | None = None,
    override_actions: np.ndarray | None = None,
    rng: at.KeyArrayLike | None = None,
) -> list[float]:
    """Compute predicted values for a trajectory, processing in batches to avoid OOM.

    Always forwards `transition.action`; V-functions ignore it internally.

    Args:
        model: Value function model.
        traj: Trajectory dict for a single episode.
        data_sharding: Sharding for multi-host FSDP.
        val_batch_size: Number of transitions per batch (before multi-host splitting).
        override_text_embeddings: If provided, replaces the trajectory's text_embeddings.
            Shape should be [seq_len, embedding_dim] and will be broadcast to all timesteps.
        override_actions: If provided, replaces the trajectory's actions.
            Shape should be [traj_len, action_horizon, action_dim].
        rng: Optional random key forwarded to `model.compute_value` for value
            functions whose inference draws randomness (e.g. a video-conditioned
            critic that samples its conditioning noise). Reused across the
            trajectory's batches; deterministic value functions ignore it.

    A trajectory whose model conditions via `expert_video_conditioning="dataset_t0"` must carry
    either a precomputed `video_latents` field (a latent-queue bundle, passed to `compute_value`
    straight through) or a `prediction_video` field (the trajectory's own future frames, from
    whichever split `traj` was built from, VAE-encoded on the fly) — `_compute_value` prefers the
    former and falls back to the latter, the `future_video_latents` `compute_value` requires under
    that mode.

    Returns:
        List of predicted values for the full trajectory.
    """
    num_devices = jax.device_count() if data_sharding is not None else 1
    traj_len = len(traj["mc_return"])

    traj = {k: v for k, v in traj.items() if _is_numeric(v)}

    # Opposite-subtask overlay: broadcast one embedding [seq, dim] -> [traj_len, seq, dim].
    if override_text_embeddings is not None:
        traj["text_embeddings"] = np.broadcast_to(
            override_text_embeddings[np.newaxis, ...],
            (traj_len, *override_text_embeddings.shape),
        )

    # Random-action overlay.
    if override_actions is not None:
        traj["actions"] = override_actions

    # Keep the validation batch shape fixed across trajectories so XLA does not
    # accumulate many compiled variants for different tail chunk sizes.
    padded_val_batch_size = int(np.ceil(val_batch_size / num_devices)) * num_devices

    all_predicted_values: list[float] = []
    for chunk_start in range(0, traj_len, padded_val_batch_size):
        chunk_end = min(chunk_start + padded_val_batch_size, traj_len)
        chunk = jax.tree.map(lambda x, s=chunk_start, e=chunk_end: x[s:e], traj)
        chunk, _ = _pad_to_length(chunk, padded_val_batch_size)

        batch = _shard_batch(chunk, data_sharding) if data_sharding is not None else chunk
        transition = _value_fn.Transition.from_batch(batch)
        predicted_values = _compute_value(
            model,
            transition.observation,
            transition.action,
            rng,
            prediction_video=transition.prediction_video,
            video_latents=transition.video_latents,
            **({"camera_present": transition.camera_present} if transition.camera_present is not None else {}),
        )

        if data_sharding is not None:
            # The value output is a global array sharded across the whole mesh — not
            # fully addressable on a multi-host pod, which the default tiled=False
            # rejects. tiled=True returns the assembled global array (shape unchanged)
            # on multi-host, and is likewise a shape-preserving no-op on one host.
            predicted_values = jax.experimental.multihost_utils.process_allgather(predicted_values, tiled=True)

        chunk_values = np.asarray(predicted_values)
        if chunk_values.ndim != 1:
            raise ValueError(f"Expected predicted values to have rank 1, got shape {chunk_values.shape}.")
        chunk_values = chunk_values[: chunk_end - chunk_start]
        all_predicted_values.extend(float(v) for v in chunk_values)

    return all_predicted_values


def seen_unseen_and_repo_id(traj: dict[str, Any]) -> tuple[str, str]:
    """Return (seen_or_unseen, repo_id) from a trajectory dict.

    Reads the per-frame `repo_id` and `is_val_only` stacks the dataset must
    attach to every trajectory it emits. `seen_or_unseen` is `"unseen"` when
    the source repo is held out of training entirely (e.g. RoboCOIN's
    `VAL_ONLY_REPOS`) and `"seen"` when the model trained on other episodes
    of the same repo. Datasets that don't propagate this metadata must be
    fixed at the source — there is no `unknown` fallback so val keys never
    silently lose their seen/unseen attribution.
    """
    repo_id_arr = traj.get("repo_id")
    is_val_only_arr = traj.get("is_val_only")
    if repo_id_arr is None or is_val_only_arr is None or len(repo_id_arr) == 0:
        raise KeyError(
            "Validation trajectory is missing 'repo_id' / 'is_val_only' stacks. "
            "Datasets must attach these per-frame so val keys carry seen/unseen attribution. "
            f"Trajectory keys: {sorted(traj.keys())}"
        )
    repo_id = str(repo_id_arr[0])
    seen_or_unseen = "unseen" if bool(is_val_only_arr[0]) else "seen"
    return seen_or_unseen, repo_id


def sub_dataset_name_or_none(traj: dict[str, Any]) -> str | None:
    """Return the originating sub-dataset name a joint loader attached, else None.

    Joint LeRobot datasets stack a per-frame `sub_dataset_name` (e.g. `robocoin`, `abc_130k`)
    next to `repo_id`; single-dataset loaders attach none.
    """
    sub_dataset_names = traj.get("sub_dataset_name")
    if sub_dataset_names is None or len(sub_dataset_names) == 0:
        return None
    return str(sub_dataset_names[0])


def prepare_validation_trajectory(
    raw_traj: dict[str, Any],
    *,
    max_trajectory_frames: int | None,
    prediction_stride: int,
    long_trajectory_threshold: int | None,
    long_trajectory_stride: int | None,
) -> tuple[dict[str, Any], int]:
    """Apply max-length truncation and (long-)trajectory striding to a raw trajectory.

    Returns the prepared trajectory and its post-processing length.
    """
    traj_len = len(raw_traj["mc_return"])

    # Truncate trajectories that are too long (e.g., > 2 minutes at 30fps = 3600 frames).
    if max_trajectory_frames is not None and traj_len > max_trajectory_frames:
        original_len = traj_len
        traj = jax.tree.map(
            lambda x, orig_len=original_len: (
                np.ascontiguousarray(x[:max_trajectory_frames])
                if isinstance(x, np.ndarray) and x.shape[0] == orig_len
                else x
            ),
            raw_traj,
        )
        traj_len = max_trajectory_frames
    else:
        traj = raw_traj

    effective_stride = prediction_stride
    if (
        long_trajectory_threshold is not None
        and long_trajectory_stride is not None
        and traj_len > long_trajectory_threshold
    ):
        effective_stride = long_trajectory_stride
    if effective_stride > 1:
        traj = jax.tree.map(
            lambda x, trajectory_length=traj_len, stride=effective_stride: (
                np.ascontiguousarray(x[::stride])
                if isinstance(x, np.ndarray) and x.shape[0] == trajectory_length
                else x
            ),
            traj,
        )
        traj_len = (traj_len + effective_stride - 1) // effective_stride

    return traj, traj_len


def generate_validation_plots(
    model: "_joint_model.JointVideoModel",
    val_dataset: Any,
    step: int,
    *,
    timer: _time_utils.Timer,
    data_sharding: jax.sharding.NamedSharding | None = None,
    val_batch_size: int = 32,
    fps: int = 10,
    source_fps: int = 30,
    max_trajectory_frames: int | None = None,
    rng: at.KeyArrayLike | None = None,
    key_prefix: str = "val",
    prediction_stride: int = 1,
    long_trajectory_threshold: int | None = None,
    long_trajectory_stride: int | None = None,
) -> tuple[int, at.KeyArrayLike | None]:
    """Generate validation plots comparing predicted values vs MC returns.

    Iterates over trajectories in val_dataset, computes predicted values in
    batches of `val_batch_size` to avoid OOM, and generates comparison plots.
    Each plot is logged to wandb per-trajectory and immediately released so
    the per-trajectory buffers (frame images, plots) don't accumulate in host
    RAM across the sweep. Returns the count of plots logged.

    The val_dataset should already have transforms applied (repack, normalize, etc.)
    via transform_iterable_dataset.

    Multi-host precondition (`data_sharding` set on a multi-process runtime):
    every process must iterate the identical val_dataset — same trajectories,
    same order, same lengths, same optional keys. The value forwards and gathers
    are cross-host collectives, so any per-host divergence in the number of
    trajectories or chunks deadlocks the pod rather than raising.

    When trajectories contain images, generates videos with camera views synced
    to the value plot. When no images are present, generates static plots.

    If the trajectory contains 'opposite_text_embeddings', will also compute and
    plot value predictions using those embeddings for comparison.

    If rng is provided, also overlays Q(s, a_random) using uniform actions in
    [-1, 1]. V-functions ignore the action, so the overlay then coincides with
    the main curve (intentional, not a bug).

    Args:
        model: Value function model.
        val_dataset: Dataset yielding trajectories (dicts with stacked arrays,
            already transformed).
        step: Current training step (for plot titles).
        timer: Timer for logging timing information.
        data_sharding: Sharding for trajectory data. Required for multi-host FSDP
            so that the trajectory batch is split across hosts.
        val_batch_size: Max transitions to process at once (avoids OOM on long
            trajectories).
        fps: Frame rate for video output when images are present.
        source_fps: Frame rate of source data. Used to subsample frames for faster rendering.
        max_trajectory_frames: Truncate trajectories longer than this many frames.
            If None, do not truncate.
        rng: Random key for generating random actions. If None, random action
            evaluation is skipped.
        key_prefix: Wandb key prefix (default "val").
        prediction_stride: Stride applied to every trajectory before predicting.
        long_trajectory_threshold: When set, trajectories longer than this use
            `long_trajectory_stride` instead of `prediction_stride`.
        long_trajectory_stride: Stride for trajectories above
            `long_trajectory_threshold`.

    Returns:
        Tuple of (count of plots logged, updated rng). Count is 0 on non-zero hosts.
    """
    num_logged = 0

    for ep_idx, raw_traj in enumerate(val_dataset):
        seen_or_unseen, repo_id = seen_unseen_and_repo_id(raw_traj)
        traj, traj_len = prepare_validation_trajectory(
            raw_traj,
            max_trajectory_frames=max_trajectory_frames,
            prediction_stride=prediction_stride,
            long_trajectory_threshold=long_trajectory_threshold,
            long_trajectory_stride=long_trajectory_stride,
        )
        del raw_traj

        # Frames without a value target (e.g. after an episode's last Flora step) carry a placeholder return; they
        # are gaps in the plotted returns and left out of the error.
        target_valid = np.asarray(traj.get("value_target_valid", np.ones(traj_len, dtype=bool)), dtype=bool)
        mc_returns = [
            float(v) if valid else float("nan") for v, valid in zip(traj["mc_return"], target_valid, strict=True)
        ]

        main_value_rng = None
        if rng is not None:
            rng, main_value_rng = jax.random.split(rng)
        with timer.context("val_predict_values"):
            predicted_values = predict_values_for_trajectory(
                model,
                traj,
                data_sharding=data_sharding,
                val_batch_size=val_batch_size,
                rng=main_value_rng,
            )[:traj_len]

        # Mean squared error on the val trajectory's slot-0 samples — directly
        # comparable to the `train-loss-eval` number printed at startup. Big
        # gap between the two = the val plot pipeline is producing predictions
        # the model wouldn't produce on the same data inside training.
        predicted_values_arr = np.asarray(predicted_values, dtype=np.float32)
        mc_returns_arr = np.asarray(mc_returns, dtype=np.float32)
        slot0_mc_mse = float(np.mean((predicted_values_arr[target_valid] - mc_returns_arr[target_valid]) ** 2))
        logging.info(f"ep={ep_idx} step={step} slot0_mc_mse={slot0_mc_mse:.6f} (over {target_valid.sum()} timesteps)")
        if jax.process_index() == 0:
            wandb.log(
                {
                    f"{key_prefix}/{seen_or_unseen}/{repo_id}/episode_{ep_idx}_slot0_mc_mse": slot0_mc_mse,
                    "step": step,
                },
                commit=True,
            )

        # Random-action overlay: Q(s, a_random). V-functions ignore the action,
        # so this curve overlaps `predicted_values` exactly.
        random_predicted_values: list[float] | None = None
        if rng is not None and "actions" in traj:
            rng, random_rng, overlay_value_rng = jax.random.split(rng, 3)
            action_shape = traj["actions"].shape
            random_actions = np.asarray(jax.random.uniform(random_rng, shape=action_shape, minval=-1.0, maxval=1.0))
            with timer.context("val_predict_random_values"):
                random_predicted_values = predict_values_for_trajectory(
                    model,
                    traj,
                    data_sharding=data_sharding,
                    val_batch_size=val_batch_size,
                    override_actions=random_actions,
                    rng=overlay_value_rng,
                )[:traj_len]

        opposite_predicted_values: list[float] | None = None
        opposite_prompts_list: list[str] | None = None
        if "opposite_text_embeddings" in traj and "text_embeddings" in traj:
            opposite_traj = {
                **traj,
                "text_embeddings": traj["opposite_text_embeddings"],
                "text_embeddings_mask": traj["opposite_text_embeddings_mask"],
            }
            opposite_value_rng = None
            if rng is not None:
                rng, opposite_value_rng = jax.random.split(rng)
            with timer.context("val_predict_opposite_values"):
                opposite_predicted_values = predict_values_for_trajectory(
                    model,
                    opposite_traj,
                    data_sharding=data_sharding,
                    val_batch_size=val_batch_size,
                    rng=opposite_value_rng,
                )[:traj_len]
            opposite_prompts_list = _decode_per_timestep_prompts(traj.get("opposite_prompt"), traj_len)

        frame_images: list[list[np.ndarray]] | None = None
        prompts: list[str] | None = None
        camera_names: list[str] = []
        if jax.process_index() == 0:
            with timer.context("val_extract_frames"):
                frame_images, prompts, camera_names = extract_frame_images_and_prompts(traj)

            with timer.context("val_create_plot"):
                key = f"{key_prefix}/{seen_or_unseen}/{repo_id}/episode_{ep_idx}_ckpt_{step}"
                plot = create_value_plot(
                    mc_returns,
                    predicted_values,
                    ep_idx,
                    step,
                    frame_images=frame_images,
                    camera_names=camera_names,
                    prompts=prompts,
                    fps=fps,
                    source_fps=source_fps,
                    opposite_predicted_values=opposite_predicted_values,
                    opposite_prompts=opposite_prompts_list,
                    random_predicted_values=random_predicted_values,
                    mc_mse=slot0_mc_mse,
                )
            wandb.log({key: plot}, commit=True)
            num_logged += 1

    return num_logged, rng


# =============================================================================
# Joint Video Validation (Trajectory-based)
# =============================================================================


def _draw_green_border(frames: np.ndarray, thickness: int = 4) -> np.ndarray:
    """Return a copy with a green border around each `[T, H, W, 3]` frame."""
    out = frames.copy()
    green = np.array([0, 255, 0], dtype=np.uint8)
    out[:, :thickness, :, :] = green
    out[:, -thickness:, :, :] = green
    out[:, :, :thickness, :] = green
    out[:, :, -thickness:, :] = green
    return out


def build_history_intro(
    history_frames: at.UInt8[np.ndarray, "t_history h w 3"], *, min_frames: int
) -> at.UInt8[np.ndarray, "t_intro h w 3"]:
    """Play nonempty observation history with a green border, then hold its final frame.

    The hold extends the intro to at least `min_frames`; longer histories are preserved in full.
    """
    assert history_frames.ndim == 4, f"expected [T,H,W,3], got {history_frames.shape}"
    num_hold_frames = max(0, min_frames - history_frames.shape[0])
    hold = np.repeat(history_frames[-1:], num_hold_frames, axis=0)
    return _draw_green_border(np.concatenate([history_frames, hold], axis=0))


def build_predicted_vs_gt_with_obs_intro(
    predicted: at.UInt8[np.ndarray, "t_pred h w 3"],
    gt: at.UInt8[np.ndarray, "t_gt h w 3"],
    intro: at.UInt8[np.ndarray, "t_intro h w 3"],
) -> at.UInt8[np.ndarray, "t_intro_plus_t stacked_h w 3"]:
    """Vertically stack predicted (top) and GT (bottom), each after the same conditioning intro.

    Tracks are truncated to their shared length. `intro` is prepended unchanged to both rows;
    use `build_history_intro` for a green-bordered intro. The GT track also gets a green border.
    """
    t = min(predicted.shape[0], gt.shape[0])
    predicted = predicted[:t]
    gt = gt[:t]

    top = np.concatenate([intro, predicted], axis=0)
    bottom = np.concatenate([intro, _draw_green_border(gt)], axis=0)
    return np.concatenate([top, bottom], axis=1)


def build_noise_samples_with_obs_intro(
    predictions: Sequence[at.UInt8[np.ndarray, "t h w 3"]],
    gt: at.UInt8[np.ndarray, "t_gt h w 3"] | None,
    intro: at.UInt8[np.ndarray, "t_intro h w 3"],
) -> at.UInt8[np.ndarray, "num_segments_times_intro_plus_t h w 3"]:
    """Play several generations of one start, optionally after the ground truth.

    Tracks are truncated to the shortest length, then each is prefixed with `intro`.
    When present, ground truth comes first and gets a green border. Sequencing the tracks
    preserves the resolution of one panel regardless of how many samples are shown.
    """
    if not predictions:
        raise ValueError("predictions must contain at least one generated video.")
    num_frames = min(prediction.shape[0] for prediction in predictions)
    if gt is not None:
        num_frames = min(num_frames, gt.shape[0])

    segments = []
    if gt is not None:
        segments.extend([intro, _draw_green_border(gt[:num_frames])])
    for prediction in predictions:
        segments.extend([intro, prediction[:num_frames]])
    return np.concatenate(segments, axis=0)


def _log_sampled_action_diagnostics(
    sampled_actions: at.Float[np.ndarray, "*b ah ad"],
    dataset_actions: at.Float[np.ndarray, "*b ah ad"],
    *,
    sample_index: int,
    step: int,
    key_prefix: str,
    is_primary: bool,
) -> None:
    """Record what the action expert emitted, next to the dataset chunk it replaced.

    Both are in the normalized space the model consumes. `per_step_magnitude` is the mean absolute
    difference between consecutive timesteps of the chunk: it separates a chunk that commands
    motion from one that holds a constant pose, which the overall spread does not — a chunk can sit
    far from zero and still be perfectly still. Diagnostics use row 0 because validation inputs are
    replicated across devices.
    """

    def _summary(chunk: at.Float[np.ndarray, "*b ah ad"]) -> dict[str, float]:
        first_row = np.asarray(chunk)[0]
        per_step = np.abs(np.diff(first_row, axis=0)).mean() if first_row.shape[0] > 1 else 0.0
        return {
            "mean": float(first_row.mean()),
            "abs_mean": float(np.abs(first_row).mean()),
            "std": float(first_row.std()),
            "min": float(first_row.min()),
            "max": float(first_row.max()),
            "per_step_magnitude": float(per_step),
        }

    sampled_summary = _summary(sampled_actions)
    dataset_summary = _summary(dataset_actions)
    logging.info(
        f"[{key_prefix}] step {step} sample {sample_index} sampled actions: {sampled_summary} | "
        f"dataset actions: {dataset_summary}"
    )
    if not is_primary:
        return
    wandb.log(
        {
            **{f"{key_prefix}/action_expert/{name}": value for name, value in sampled_summary.items()},
            **{f"{key_prefix}/dataset_actions/{name}": value for name, value in dataset_summary.items()},
        },
        commit=False,
    )


def video_validation_batch(
    sample: dict[str, Any], *, text_mask_mode: Literal["dataset", "ones"], substitute_actions: bool
) -> dict[str, Any]:
    """Select the video model inputs and check the conditioning contract before replication."""
    if "observation_video" not in sample:
        raise KeyError(
            "generate_joint_video_validation_logs: sample is missing 'observation_video'; every "
            "video-validation sample must carry the observation frames the model conditions on."
        )
    if "prediction_video" not in sample:
        raise KeyError(
            "generate_joint_video_validation_logs: sample is missing 'prediction_video'; the video-samples "
            "dataset must decode the ground-truth prediction frames (see DataConfig.image_views and "
            "data_loader.build_validation_datasets)."
        )

    batch: dict[str, Any] = {
        "observation_video": sample["observation_video"],
        "text_embeddings": sample["text_embeddings"],
        "actions": sample["actions"],
        "prediction_video": sample["prediction_video"],
    }
    if "video_conditioning_actions" in sample:
        # A model with its own video-conditioning horizon reads this longer window instead of
        # `actions`, so an action substitution would leave the generated video untouched.
        if substitute_actions:
            raise ValueError(
                "Action substitution does not reach a model that conditions video on "
                "'video_conditioning_actions'; the substituted chunk would be ignored."
            )
        batch["video_conditioning_actions"] = sample["video_conditioning_actions"]
    if text_mask_mode == "dataset":
        if "text_embeddings_mask" not in sample:
            raise KeyError("text_mask_mode='dataset' requires sample key 'text_embeddings_mask'.")
        batch["text_embeddings_mask"] = sample["text_embeddings_mask"]
    elif text_mask_mode == "ones":
        batch["text_embeddings_mask"] = np.ones(np.asarray(sample["text_embeddings"]).shape[:-1], dtype=bool)
    if "latent_text_masks" in sample:
        # Per-latent prompts share the packed `text_embeddings`; an all-ones prompt mask would read them all.
        if text_mask_mode != "dataset":
            raise ValueError("Per-latent prompts require text_mask_mode='dataset'.")
        batch["latent_text_masks"] = sample["latent_text_masks"]
        batch["latent_text_slots"] = sample["latent_text_slots"]
    for key in (
        "state",
        "fps",
        "camera_present",
        "arm_present",
        "state_history",
        "state_history_is_pad",
        "action_history",
        "action_history_is_pad",
    ):
        if key in sample:
            batch[key] = sample[key]
    return batch


def _render_validation_grid(
    sample: dict[str, Any],
    predictions: Sequence[at.UInt8[np.ndarray, "t h w 3"]],
    *,
    history_offsets: tuple[float, ...],
    history_labels: Sequence[str],
    predicted_labels: Sequence[str],
    ground_truth_labels: Sequence[str],
    pause_frames: int,
    show_ground_truth: bool,
) -> at.UInt8[np.ndarray, "frames height width 3"]:
    """Render one start on the primary host, including its conditioning history and caption."""
    target_video = _logging_utils.composite_video_to_uint8_thwc(sample["prediction_video"][0])
    history_frames = _logging_utils.composite_video_to_uint8_thwc(sample["observation_video"][0])
    if history_frames.shape[0] != len(history_offsets):
        raise ValueError(
            f"observation_video carries {history_frames.shape[0]} frames but the model conditions on "
            f"{len(history_offsets)} history offsets {history_offsets}."
        )
    intro = build_history_intro(
        _logging_utils.stamp_frame_labels(history_frames, history_labels), min_frames=pause_frames
    )
    stamped_target_video = _logging_utils.stamp_frame_labels(target_video, ground_truth_labels)
    stamped_predicted_videos = [_logging_utils.stamp_frame_labels(video, predicted_labels) for video in predictions]

    if len(predictions) == 1 and show_ground_truth:
        grid = build_predicted_vs_gt_with_obs_intro(stamped_predicted_videos[0], stamped_target_video, intro)
    else:
        grid = build_noise_samples_with_obs_intro(
            stamped_predicted_videos, stamped_target_video if show_ground_truth else None, intro
        )
    # Caption per sample rather than per trajectory: a trajectory's starts can span
    # different subtask instructions, and the grids are concatenated time-wise.
    sample_prompts = _decode_per_timestep_prompts(sample.get("prompt"), 1)
    if sample_prompts:
        grid = _logging_utils.append_caption_band(grid, sample_prompts[0])
    return grid


def generate_joint_video_validation_logs(
    model: "_joint_model.JointVideoModel",
    val_trajectories: Iterable[dict[str, Any]],
    *,
    mesh: jax.sharding.Mesh,
    rng: at.KeyArrayLike,
    step: int,
    fps: float = 5,
    key_prefix: str = "val_joint",
    actions_from_action_expert: bool = False,
    action_overrides: tuple[at.Float[np.ndarray, "1 action_horizon action_dim"], ...] | None = None,
    action_clip_bounds: tuple[float, float] | None = None,
    text_mask_mode: Literal["dataset", "ones"] = "dataset",
    action_conditioning_duration_seconds: float | None = None,
    samples_per_start: int = 1,
    show_ground_truth: bool = True,
) -> tuple[int, at.KeyArrayLike]:
    """Render predicted-vs-GT video grids per trajectory, log per-trajectory.

    Consumes a per-`(trajectory, start)` sample iterator (from
    `iter_validation_samples` / `create_validation_dataset` in sample mode).
    Each yielded sample is shaped as a 1-frame "trajectory" with
    `[1, 3, T_obs/T_pred, H, W]` image-view fields, plus the metadata fields
    `_validation_traj_idx` (groups samples by trajectory) and
    `_validation_is_last_sample` (marks the final sample of each trajectory).

    For each sample, builds the batch, calls `model.generate_latents` +
    `model.latents_to_videos_uint8` to get the predicted future frames, and
    by default stacks them above the GT prediction frames into a `[T_pred, 2H, W, 3]`
    grid. Per-trajectory grids accumulate until `_validation_is_last_sample`,
    at which point they are concatenated time-wise and logged as one wandb
    video.

    Generation deliberately leaves `classifier_free_guidance_scale` unset so it
    resolves from the model config, making these videos reflect the same
    guidance used at rollout time. This differs from the training-batch
    diagnostics below, which force guidance off because the training batch
    carries no negative text embeddings.

    `actions_from_action_expert` replaces the dataset's action chunk with one the
    model samples from the same observation and instruction through `sample_actions`.
    It answers a different question than the default: instead of "can the model
    render this known future", it asks "what does the model do here", which is
    the only form available when the episode carries no real motion to condition
    on. It requires an action-flow head; without one the model has nothing to
    sample from, so this raises rather than silently falling back to the
    dataset's actions.

    `action_overrides` contains singleton-batch chunks in normalized model space and cycles through
    them by sample index. `action_clip_bounds` clips whichever action source is selected before video
    generation. `text_mask_mode="dataset"` requires and preserves the embedding mask, while
    `"ones"` marks every text-embedding position valid.

    `action_conditioning_duration_seconds` shortens the action window the video is conditioned on,
    for a model trained on a mixture of conditioning durations. None uses the longest duration it
    trained on.

    The ground-truth track is the sample's raw `prediction_video`.

    `samples_per_start` generates that many videos per start from the same conditioning, differing
    only in the noise the sampler starts from. More than one switches the grid from the two-row
    predicted-over-GT layout to one row that plays the ground truth and then each generation in
    sequence (`build_noise_samples_with_obs_intro`).

    `show_ground_truth=False` omits the target track for initial-condition datasets that repeat the
    observation as loader scaffolding but did not record a real future video.

    Multi-host: `generate_latents` reads FSDP-sharded model parameters, so every
    process must run it in lockstep. The validation-sample iterator is
    host-deterministic (identical samples in identical order on every process),
    so all hosts run the generation on `mesh`-replicated inputs together; only
    host 0 keeps the result to accumulate grids and write to wandb.
    """
    if actions_from_action_expert and action_overrides is not None:
        raise ValueError("actions_from_action_expert and action_overrides are mutually exclusive.")
    if action_overrides is not None and not action_overrides:
        raise ValueError("action_overrides must contain at least one action chunk.")
    if text_mask_mode not in {"dataset", "ones"}:
        raise ValueError(f"Unknown text_mask_mode: {text_mask_mode!r}.")
    if samples_per_start < 1:
        raise ValueError(f"samples_per_start must be at least 1, got {samples_per_start}.")
    num_devices = jax.device_count()
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def _make_replicated_array(
        value: at.ArrayLike,
        *,
        repeat_singleton_batch: bool = False,
    ) -> jax.Array:
        """Create a mesh-replicated array from identical host-local data.

        When requested, repeat a singleton batch to `num_devices` rows so the
        model can shard activations over the whole mesh. The rows share
        conditioning and differ only through sampling noise; only row 0 is
        retained for logging.
        """
        array = np.asarray(value)
        if repeat_singleton_batch and array.ndim >= 1 and array.shape[0] == 1:
            array = np.repeat(array, num_devices, axis=0)
        return jax.make_array_from_process_local_data(replicated, array)

    rng, generation_base_key = jax.random.split(rng)
    replicated_generation_base_key = jax.random.wrap_key_data(
        _make_replicated_array(jax.random.key_data(generation_base_key))
    )
    replicated_action_base_key = None
    if actions_from_action_expert:
        rng, action_base_key = jax.random.split(rng)
        replicated_action_base_key = jax.random.wrap_key_data(
            _make_replicated_array(jax.random.key_data(action_base_key))
        )

    is_primary = jax.process_index() == 0
    num_logged = 0
    pause_frames = max(1, round(fps))
    history_offsets = tuple(model.config.obs_history_offsets)
    prediction_offsets = tuple(model.config.prediction_video_offsets)
    history_labels = _logging_utils.offset_labels(history_offsets, "history")
    predicted_labels = _logging_utils.offset_labels(prediction_offsets, "predicted")
    ground_truth_labels = _logging_utils.offset_labels(prediction_offsets, "ground truth")
    current_traj_idx: int | None = None
    current_seen_or_unseen: str | None = None
    current_repo_id: str | None = None
    current_sub_dataset_name: str | None = None
    grids: list[np.ndarray] = []

    for sample_index, sample in enumerate(val_trajectories):
        batch = video_validation_batch(
            sample,
            text_mask_mode=text_mask_mode,
            substitute_actions=actions_from_action_expert or action_overrides is not None,
        )
        global_batch = {key: _make_replicated_array(value, repeat_singleton_batch=True) for key, value in batch.items()}

        # Sampling the action chunk is a collective over sharded parameters too, so it runs on
        # every host in lockstep alongside generation below. The rows share conditioning and
        # differ only through noise, so each carries an independent action sample.
        if actions_from_action_expert:
            assert replicated_action_base_key is not None
            action_key = jax.random.fold_in(replicated_action_base_key, sample_index)
            action_observation = _model.Observation.from_dict(
                {
                    **global_batch,
                    "state": global_batch.get("state", jnp.zeros((num_devices, 0), dtype=jnp.float32)),
                }
            )
            sampled_actions = model.sample_actions(
                action_key,
                _value_fn.Transition(
                    observation=action_observation,
                    arm_present=global_batch.get("arm_present"),
                    camera_present=global_batch.get("camera_present"),
                    action_history=global_batch.get("action_history"),
                    action_history_is_pad=global_batch.get("action_history_is_pad"),
                ),
            )
            # An action-conditioned video cannot be read without knowing the chunk it was
            # conditioned on: a motionless prediction means something entirely different when the
            # expert asked for motion than when it asked for none. Log both the sampled chunk and
            # the dataset chunk it replaced, in the normalized space the model consumes.
            _log_sampled_action_diagnostics(
                np.asarray(sampled_actions.actions),
                np.asarray(global_batch["actions"]),
                sample_index=sample_index,
                step=step,
                key_prefix=key_prefix,
                is_primary=is_primary,
            )
            global_batch = {**global_batch, "actions": sampled_actions.actions}
        elif action_overrides is not None:
            override_index = sample_index % len(action_overrides)
            override = np.asarray(action_overrides[override_index], dtype=np.float32)
            expected_shape = np.asarray(sample["actions"]).shape
            if override.shape != expected_shape:
                raise ValueError(
                    f"Action override {override_index} has shape {override.shape}, expected {expected_shape}."
                )
            logging.info(f"[{key_prefix}] sample {sample_index} uses reference action override {override_index}")
            global_batch = {
                **global_batch,
                "actions": _make_replicated_array(override, repeat_singleton_batch=True),
            }

        if action_clip_bounds is not None:
            clip_min, clip_max = action_clip_bounds
            for action_key in ("actions", "video_conditioning_actions"):
                if action_key not in global_batch:
                    continue
                unclipped_actions = global_batch[action_key]
                clipped_actions = jnp.clip(unclipped_actions, clip_min, clip_max)
                num_clipped = int(np.count_nonzero(np.asarray(unclipped_actions) != np.asarray(clipped_actions)))
                logging.info(
                    f"[{key_prefix}] sample {sample_index} clipped {num_clipped} {action_key} values "
                    f"to [{clip_min}, {clip_max}]"
                )
                global_batch = {**global_batch, action_key: clipped_actions}

        # Generation and VAE decoding are collectives over sharded parameters,
        # so every host executes them with the same per-sample key. Keys are drawn from a flat
        # index over (sample, noise draw), so `samples_per_start=1` folds in the same per-sample
        # index as a run that never set it.
        sample_predicted_videos: list[np.ndarray] = []
        for noise_index in range(samples_per_start):
            generation_key = jax.random.fold_in(
                replicated_generation_base_key, sample_index * samples_per_start + noise_index
            )
            output = model.generate_latents(
                global_batch,
                rng=generation_key,
                max_videos=num_devices,
                action_conditioning_duration_seconds=action_conditioning_duration_seconds,
                cache_observation_conditioning=model.config.backbone.validation_solver == "pdd",
            )
            predicted_videos = model.latents_to_videos_uint8(
                output.predicted, obs_video=global_batch["observation_video"]
            )
            if is_primary:
                sample_predicted_videos.append(predicted_videos[0][0])

        if not is_primary:
            continue

        sample_traj_idx = int(np.asarray(sample["_validation_traj_idx"]).reshape(-1)[0])
        is_last_sample = bool(np.asarray(sample["_validation_is_last_sample"]).reshape(-1)[0])

        if current_traj_idx is None or sample_traj_idx != current_traj_idx:
            current_traj_idx = sample_traj_idx
            current_seen_or_unseen, current_repo_id = seen_unseen_and_repo_id(sample)
            current_sub_dataset_name = sub_dataset_name_or_none(sample)
            grids = []

        grid = _render_validation_grid(
            sample,
            sample_predicted_videos,
            history_offsets=history_offsets,
            history_labels=history_labels,
            predicted_labels=predicted_labels,
            ground_truth_labels=ground_truth_labels,
            pause_frames=pause_frames,
            show_ground_truth=show_ground_truth,
        )
        grids.append(grid)

        if not is_last_sample:
            continue
        # Concatenate per-start tracks along time so one video covers every sampled start in the
        # trajectory. A caption band is as tall as its wrapped caption, so the starts' grids differ
        # in height when their prompts wrap to different line counts; black rows below the shorter
        # ones bring them to the tallest.
        tallest_grid_height = max(grid.shape[1] for grid in grids)
        video_array = np.concatenate(
            [np.pad(grid, ((0, 0), (0, tallest_grid_height - grid.shape[1]), (0, 0), (0, 0))) for grid in grids],
            axis=0,
        )
        # One wandb section per sub-dataset (`val_joint_robocoin/...`) so each dataset's
        # videos group separately instead of piling into one `val_joint/` panel.
        section = key_prefix if current_sub_dataset_name is None else f"{key_prefix}_{current_sub_dataset_name}"
        key_base = f"{section}/{current_seen_or_unseen}/{current_repo_id}/episode_{current_traj_idx}_step_{step}"
        video = wandb.Video(
            _logging_utils.video_to_wandb_tensor(video_array),
            fps=fps,
            format="mp4",
        )
        wandb.log({key_base: video}, commit=True)
        num_logged += 1
        # Release the encoded buffers before the next trajectory accumulates.
        del video, video_array

        grids = []
        current_traj_idx = None

    return num_logged, rng


class ActionConditioningPass(NamedTuple):
    """One generation pass of video validation over a restored checkpoint."""

    duration_seconds: float | None
    key_prefix: str


def _action_conditioning_label(duration_seconds: float) -> str:
    """The duration as it appears in a wandb key: `0.75` is `0_75`, matching the model's per-duration loss keys."""
    return f"{duration_seconds:g}".replace(".", "_")


def video_validation_action_conditioning_passes(
    config: _config.TrainConfig, *, key_prefix: str
) -> tuple[ActionConditioningPass, ...]:
    """The generation passes video validation makes over each restored checkpoint.

    Without a sweep that is one pass at `config.video_validation_action_conditioning_seconds` under `key_prefix`
    unchanged. With one it is a pass per swept duration, in the config's order, under
    `{key_prefix}_actcond_{label}s`, so the videos of different durations never share a wandb key. The suffix
    precedes the sub-dataset name that `generate_joint_video_validation_logs` appends, giving sections like
    `val_joint_actcond_1s_<sub_dataset>`.
    """
    sweep = config.video_validation_action_conditioning_seconds_sweep
    if not sweep:
        return (ActionConditioningPass(config.video_validation_action_conditioning_seconds, key_prefix),)
    return tuple(
        ActionConditioningPass(seconds, f"{key_prefix}_actcond_{_action_conditioning_label(seconds)}s")
        for seconds in sweep
    )


def generate_joint_video_validation_logs_over_durations(
    config: _config.TrainConfig,
    *,
    key_prefix: str,
    rng: at.KeyArrayLike,
    **generation_kwargs: Any,
) -> tuple[int, at.KeyArrayLike]:
    """Run `generate_joint_video_validation_logs` once per action-conditioning pass of `config`.

    `generation_kwargs` are that function's other arguments, shared by every pass. Every pass starts from the
    same `rng`, so the videos of different durations start from the same sampler noise and differ only in how
    much of the action window the model sees. Each pass returns the same advanced key, which is also what a
    config without a sweep returns, so a sweep leaves later random draws where they would otherwise be.

    Returns the number of videos logged over all passes and that advanced key.
    """
    total_logged = 0
    advanced_rng = rng
    for conditioning_pass in video_validation_action_conditioning_passes(config, key_prefix=key_prefix):
        num_logged, advanced_rng = generate_joint_video_validation_logs(
            rng=rng,
            key_prefix=conditioning_pass.key_prefix,
            action_conditioning_duration_seconds=conditioning_pass.duration_seconds,
            **generation_kwargs,
        )
        total_logged += num_logged
    return total_logged, advanced_rng


# =============================================================================
# Sampling diagnostics (full inference vs the dataset target)
# =============================================================================


def action_generation_metrics_step(
    state: training_utils.TrainState,
    batch: dict[str, Any],
    rng: at.KeyArrayLike,
) -> dict[str, at.Array]:
    """Measure generated actions against the current batch's action target.

    Uses the model's sampling-loss contract, which runs the same sampler used at rollout. The joint video
    model reports masked L1/MSE in normalized action space plus L1 per action dimension.

    Under `expert_video_conditioning="dataset_t0"`, `compute_sampling_loss` requires externally
    supplied `future_video_latents` (the generation pipeline that would produce them at inference
    time is out of scope for this training-time diagnostic); `_teacher_forced_future_video_latents`
    resolves them from the batch the same way `_compute_value` does, preferring a precomputed
    `video_latents` (a latent-queue bundle) and otherwise VAE-encoding `prediction_video`.
    """
    model = nnx.merge(state.model_def, state.params)
    transition = _value_fn.Transition.from_batch(batch)
    future_video_latents = _teacher_forced_future_video_latents(
        model, transition.observation, transition.prediction_video, transition.video_latents
    )
    target_actions = _model.Actions.from_dict(batch)
    sampling_metrics = model.compute_sampling_loss(
        rng, transition, target_actions, future_video_latents=future_video_latents
    )
    return {
        key.replace("sampling/l1", "action_l1").replace("sampling/mse", "action_mse"): value
        for key, value in sampling_metrics.items()
    }


def heldout_loss_step(
    state: training_utils.TrainState,
    batch: dict[str, Any],
    rng: at.KeyArrayLike,
) -> dict[str, at.Array]:
    """The training loss of `batch` under the online weights and, when the run keeps them, the EMA weights.

    The loss runs with `train=False` (no augmentation), and the caller passes the same `rng` for a batch at every
    step, so the noise and noise levels are fixed and the curves move only with the weights.
    """
    transition = _value_fn.Transition.from_batch(batch)
    metrics: dict[str, at.Array] = {}
    for weights_name, params in (("online", state.params), ("ema", state.ema_params)):
        if params is None:
            continue
        model = nnx.merge(state.model_def, params)
        per_sample_loss, _ = model.compute_loss(transition, train=False, rng=rng)
        metrics[f"loss_{weights_name}"] = jnp.mean(per_sample_loss)
    return metrics


def video_generation_metrics_step(
    state: training_utils.TrainState,
    batch: dict[str, Any],
    rng: at.KeyArrayLike,
) -> dict[str, at.Array]:
    """Measure generated video latents against the current batch's target latents.

    Runs the joint model's `generate_latents` (the same sampler used at rollout) with
    CFG disabled (so no negative text embeddings are required) and reports L1/MSE
    between the generated prediction and VAE-encoded target. Per-frame L1
    averages over batch, channel, and spatial axes. Finiteness metrics identify
    whether invalid values came from the sampler or target. Metrics are unmasked.
    """
    model = nnx.merge(state.model_def, state.params)
    generated = model.generate_latents(
        batch,
        rng=rng,
        max_videos=-1,
        classifier_free_guidance_scale=0.0,
        cache_observation_conditioning=model.config.backbone.validation_solver == "pdd",
    )
    predicted = generated.predicted.astype(jnp.float32)
    target = generated.gt.astype(jnp.float32)
    difference = predicted - target
    absolute_difference = jnp.abs(difference)
    per_frame_l1 = jnp.mean(absolute_difference, axis=(0, 1, 3, 4))
    metrics: dict[str, at.Array] = {
        "video_l1": jnp.mean(absolute_difference),
        "video_mse": jnp.mean(difference**2),
    }
    metrics.update(
        {
            f"video_l1_per_frame/frame{frame_index:02d}": per_frame_l1[frame_index]
            for frame_index in range(per_frame_l1.shape[0])
        }
    )
    for name, array in (("predicted", predicted), ("gt", target)):
        metrics[f"video_gen/{name}_nan_frac"] = jnp.mean(jnp.isnan(array).astype(jnp.float32))
        metrics[f"video_gen/{name}_inf_frac"] = jnp.mean(jnp.isinf(array).astype(jnp.float32))
        metrics[f"video_gen/{name}_absmax_finite"] = jnp.max(jnp.where(jnp.isfinite(array), jnp.abs(array), 0.0))
    return metrics
