"""Shared logging utilities for training scripts.

This module provides common logging setup, wandb initialization, and metric
logging helpers used across training scripts (train.py, train_value_function.py, etc.).
"""

from collections.abc import Sequence
import dataclasses
import functools
import logging
import math
from typing import TYPE_CHECKING, Any

import etils.epath as epath
from flax import traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import wandb

import optimist.shared.nnx_utils as nnx_utils
import optimist.training.config as _config
import optimist.training.sharding as _sharding
import optimist.training.utils as _training_utils
from optimist.value_functions import base_value_functions as _value_fn
import optimist_core.array_typing as at
from optimist_data.rolling_fragments import cache as _rolling_fragment_cache
from optimist_data.rolling_fragments import store as _rolling_fragment_store

if TYPE_CHECKING:
    from PIL import ImageFont

# =============================================================================
# Logging Setup
# =============================================================================


def init_logging() -> None:
    """Configure logging with a compact format for better readability."""
    level_mapping = {
        "DEBUG": "D",
        "INFO": "I",
        "WARNING": "W",
        "ERROR": "E",
        "CRITICAL": "C",
    }

    class CustomFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def json_safe(value: Any) -> Any:
    """Recursively coerce frozenset/set to sorted lists for wandb config serialization.

    wandb's JSONEncoder rejects frozenset/set, so they must be coerced to sorted
    lists to survive `wandb.init(config=...)`.
    """
    if isinstance(value, frozenset | set):
        return sorted(json_safe(v) for v in value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(json_safe(v) for v in value)
    return value


def init_wandb(
    config: _config.TrainConfig,
    *,
    resuming: bool,
    log_code: bool = False,
    enabled: bool = True,
    multi_process: bool = False,
) -> None:
    """Initialize Weights & Biases for experiment tracking.

    Args:
        config: Training configuration.
        resuming: Whether resuming from an existing run.
        log_code: Whether to log source code to wandb.
        enabled: Whether wandb is enabled.
        multi_process: If True, only initialize on JAX process 0 (for TPU/multi-host).
    """
    if multi_process and jax.process_index() != 0:
        wandb.init(mode="disabled")
        return

    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming and not config.new_wandb_run:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        run_name = config.exp_name or config.name
        wandb.init(
            name=run_name,
            group=run_name,
            config=json_safe(dataclasses.asdict(config)),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


# =============================================================================
# Training Metric Logging
# =============================================================================


def raise_on_nonfinite_training_metrics(train_metrics: dict[str, Any], step: int) -> None:
    """Raise when a logging step reports a non-finite loss or available gradient norm."""
    monitored_keys = ("loss",) + (("grad_norm",) if "grad_norm" in train_metrics else ())
    nonfinite_keys = [key for key in monitored_keys if not math.isfinite(float(train_metrics[key]))]
    if not nonfinite_keys:
        return

    diagnostic_keys = ("loss", "grad_norm", "joint/total_loss", "video/loss", "value/loss")
    debug_keys = tuple(sorted(key for key in train_metrics if key.startswith("debug/")))
    diagnostics = {
        key: float(train_metrics[key])
        for key in (*diagnostic_keys, *debug_keys)
        if key in train_metrics and jnp.ndim(train_metrics[key]) == 0
    }
    diagnostics_str = ", ".join(f"{key}={value}" for key, value in diagnostics.items())
    raise FloatingPointError(
        f"Non-finite {sorted(nonfinite_keys)} at step {step} [{diagnostics_str}]. "
        "Aborting after the first detected invalid update."
    )


def materialize_wandb_histograms(train_metrics: dict[str, Any]) -> None:
    """Replace precomputed count/edge metric pairs with `wandb.Histogram` values in place.

    Models emit `histogram/<name>__counts` and `histogram/<name>__edges` arrays so only a
    fixed-size summary crosses the host boundary. Call this after transferring metrics to NumPy.
    """
    counts_suffix = "__counts"
    for counts_key in [key for key in train_metrics if key.endswith(counts_suffix)]:
        base_key = counts_key[: -len(counts_suffix)]
        edges_key = f"{base_key}__edges"
        if edges_key not in train_metrics:
            raise KeyError(f"Histogram counts key {counts_key!r} has no matching edges key {edges_key!r}.")
        counts = np.asarray(train_metrics.pop(counts_key))
        edges = np.asarray(train_metrics.pop(edges_key))
        train_metrics[base_key] = wandb.Histogram(np_histogram=(counts.tolist(), edges.tolist()))


def compute_training_batch_statistics(transition: _value_fn.Transition) -> dict[str, at.Array]:
    """Summary statistics of a training batch's observations, actions, value targets and video latents."""

    def _summary_metrics(prefix: str, values: at.Array) -> dict[str, at.Array]:
        return {
            f"{prefix}_mean": jnp.mean(values),
            f"{prefix}_std": jnp.std(values),
            f"{prefix}_min": jnp.min(values),
            f"{prefix}_max": jnp.max(values),
        }

    obs_state = transition.observation.state
    stats = _summary_metrics("batch/obs", obs_state)
    stats.update(_summary_metrics("batch/action", transition.action))
    if transition.next_observation is None:
        return stats

    next_obs_state = transition.next_observation.state
    termination_float = transition.termination.astype(jnp.float32)
    stats.update(_summary_metrics("batch/next_obs", next_obs_state))
    stats.update(_summary_metrics("batch/next_action", transition.next_action))
    stats.update(_summary_metrics("batch/reward", transition.reward))
    stats.update(_summary_metrics("batch/mc_return", transition.mc_return))
    stats.update(_summary_metrics("batch/termination", termination_float))
    stats["batch/truncation_mean"] = jnp.mean(transition.truncation.astype(jnp.float32))

    if transition.video_latents is not None:
        stats.update(_summary_metrics("batch/video_latents", transition.video_latents))
    return stats


def rolling_fragment_metrics(
    ready_pool: _rolling_fragment_cache.ReadyPoolMetrics,
    raw_video_cache: _rolling_fragment_store.RawVideoCacheMetrics,
    materialization: _rolling_fragment_store.FragmentMaterializationMetrics,
) -> dict[str, float | int]:
    """Map rolling-fragment runtime measurements to stable training-log keys."""
    return {
        "dataset/rolling_ready_fragments": ready_pool.ready_fragments,
        "dataset/rolling_ready_transitions": ready_pool.ready_transitions,
        "dataset/rolling_ready_gib": ready_pool.ready_bytes / 1024**3,
        "dataset/rolling_outstanding_leases": ready_pool.outstanding_leases,
        "dataset/rolling_stream_fragments_remaining": ready_pool.stream_fragments_remaining,
        "dataset/rolling_window_rolls": ready_pool.window_rolls,
        "dataset/raw_video_cache_requests": raw_video_cache.requests,
        "dataset/raw_video_ram_cache_misses": raw_video_cache.ram_cache_misses,
        "dataset/raw_video_backing_cache_hits": raw_video_cache.backing_cache_hits,
        "dataset/raw_video_cache_downloads": raw_video_cache.downloads,
        "dataset/raw_video_cache_hit_fraction": 1.0
        - raw_video_cache.ram_cache_misses / max(1, raw_video_cache.requests),
        "dataset/raw_video_local_cache_hit_fraction": 1.0
        - raw_video_cache.downloads / max(1, raw_video_cache.requests),
        "dataset/raw_video_backing_hit_fraction": raw_video_cache.backing_cache_hits
        / max(1, raw_video_cache.ram_cache_misses),
        "dataset/raw_video_cache_downloaded_gib": raw_video_cache.downloaded_bytes / 1024**3,
        "dataset/raw_video_prepare_seconds": raw_video_cache.prepare_seconds,
        "dataset/materialized_fragments": materialization.fragments,
        "dataset/materialization_cache_hits": materialization.cache_hits,
        "dataset/materialization_total_seconds": materialization.total_seconds,
        "dataset/materialization_payload_seconds": materialization.payload_seconds,
        "dataset/materialization_fragment_publish_seconds": materialization.fragment_publish_seconds,
    }


# =============================================================================
# Parameter Logging
# =============================================================================


def flatten_param_keys(params: dict[str, Any]) -> list[str]:
    """Get flattened keys from a nested param dict."""
    flattened = traverse_util.flatten_dict(params)
    return ["/".join(str(p) for p in k) for k in flattened]


def log_initialized_params(
    full_params: nnx.State,
    loaded_keys: frozenset[str],
    prefix: str,
) -> None:
    """Log which parameters were randomly initialized (not loaded from checkpoint)."""
    full_keys = set(flatten_param_keys(full_params.to_pure_dict()))
    initialized_keys = sorted(full_keys - loaded_keys)

    if not initialized_keys:
        logging.info(f"{prefix}: All parameters loaded from checkpoint")
        return

    logging.info(f"{prefix}: {len(initialized_keys)} parameter groups initialized from scratch:")
    for key in initialized_keys:
        logging.info(f"  - {key}")


def log_frozen_params(
    full_params: nnx.State,
    trainable_filter: nnx.filterlib.Filter,
    prefix: str,
) -> None:
    """Log which parameters are frozen (not trainable)."""
    full_keys = set(flatten_param_keys(full_params.to_pure_dict()))
    trainable_keys = set(flatten_param_keys(full_params.filter(trainable_filter).to_pure_dict()))
    frozen_keys = sorted(full_keys - trainable_keys)

    if not frozen_keys:
        logging.info(f"{prefix}: No parameters frozen (all trainable)")
        return

    logging.info(f"{prefix}: {len(frozen_keys)} parameter groups frozen:")
    for key in frozen_keys:
        logging.info(f"  - {key}")


def log_param_counts(
    params: nnx.State,
    loaded_count: int,
    loaded_keys: frozenset[str],
    trainable_filter: nnx.filterlib.Filter,
    *,
    resuming: bool,
    label: str,
) -> dict[str, float]:
    """Log parameter counts for a model component and return wandb metrics.

    Args:
        params: Model parameter state.
        loaded_count: Number of parameters loaded from checkpoint.
        loaded_keys: Set of parameter keys that were loaded.
        trainable_filter: Filter for trainable parameters.
        resuming: Whether resuming from checkpoint.
        label: Label for the model component (e.g., "Critic", "Policy").

    Returns:
        Dictionary of metrics for wandb logging.
    """
    total = nnx_utils.count_parameters(params)
    trainable = nnx_utils.count_parameters(params.filter(trainable_filter))
    frozen = total - trainable
    initialized = total - loaded_count
    prefix = label.lower()

    logging.info(f"{label} parameter counts:")
    logging.info(f"  Total:       {total:,}")
    logging.info(f"  Trainable:   {trainable:,}")
    logging.info(f"  Frozen:      {frozen:,}")
    if frozen > 0:
        log_frozen_params(params, trainable_filter, prefix=label)
    if not resuming:
        logging.info(f"  Loaded:      {loaded_count:,}")
        logging.info(f"  Initialized: {initialized:,}")
        log_initialized_params(params, loaded_keys, prefix=label)
    else:
        logging.info("  (Resumed from checkpoint - all params restored)")

    metrics: dict[str, float] = {
        f"model/{prefix}_num_parameters": float(total),
        f"model/{prefix}_trainable_parameters": float(trainable),
        f"model/{prefix}_frozen_parameters": float(frozen),
    }
    if not resuming:
        metrics[f"model/{prefix}_loaded_parameters"] = float(loaded_count)
        metrics[f"model/{prefix}_initialized_parameters"] = float(initialized)
    return metrics


# =============================================================================
# WandB Media Helpers
# =============================================================================


def image_to_wandb(image: np.ndarray) -> wandb.Image:
    """Convert image array to wandb.Image for logging.

    Accepts uint8 [H, W, C], or float in [-1, 1] which is mapped back to uint8
    with a saturating cast.
    """
    image_array = np.asarray(image)

    if np.issubdtype(image_array.dtype, np.floating):
        image_array = np.clip((image_array + 1.0) * 127.5, 0, 255).astype(np.uint8)
    assert image_array.dtype == np.uint8, f"Expected uint8 image, got {image_array.dtype}"
    assert image_array.ndim == 3, f"Expected 3D image [H, W, C], got shape {image_array.shape}"

    return wandb.Image(image_array)


def video_to_wandb_tensor(video: np.ndarray) -> np.ndarray:
    """Convert [T, H, W, C] uint8 video to [T, C, H, W] format for wandb."""
    if video.ndim != 4:
        raise ValueError(f"Expected video with shape [T, H, W, C], got shape {video.shape}")
    if video.dtype != np.uint8:
        raise ValueError(f"Expected uint8 video, got dtype {video.dtype}")
    return np.transpose(video, (0, 3, 1, 2))


def first_local_batch_element(array: jax.Array) -> np.ndarray:
    """Returns the first batch element using only local addressable data."""
    local_array = array.addressable_shards[0].data if array.addressable_shards else array
    return np.asarray(jax.device_get(local_array))[0]


def log_first_batch_images(batch: dict[str, Any]) -> None:
    """Log sample images from first batch to wandb for debugging."""
    images_to_log = {}

    if "image" in batch and isinstance(batch["image"], dict):
        for cam_name, img_array in batch["image"].items():
            img = first_local_batch_element(img_array)
            images_to_log[f"input_images/current_obs/{cam_name}"] = image_to_wandb(img)

    if "next_image" in batch and isinstance(batch["next_image"], dict):
        for cam_name, img_array in batch["next_image"].items():
            img = first_local_batch_element(img_array)
            images_to_log[f"input_images/next_obs/{cam_name}"] = image_to_wandb(img)

    if images_to_log:
        wandb.log(images_to_log, step=0)
        logging.info(f"Logged {len(images_to_log)} debug images to wandb")


def composite_video_to_uint8_thwc(video_chw: np.ndarray) -> np.ndarray:
    """[3, T, H, W] float in [-1, 1] → [T, H, W, 3] uint8."""
    assert video_chw.ndim == 4, f"expected 4D [3,T,H,W], got {video_chw.shape}"
    assert video_chw.shape[0] == 3, f"expected leading dim 3 [3,T,H,W], got {video_chw.shape}"
    thwc = np.transpose(video_chw, (1, 2, 3, 0))
    return np.clip((thwc + 1.0) * 127.5, 0, 255).astype(np.uint8)


@functools.cache
def _label_font(font_size: int) -> "ImageFont.FreeTypeFont":
    """Load matplotlib's bundled DejaVu Sans font at the requested pixel size."""
    import matplotlib as mpl
    from PIL import ImageFont

    font_path = epath.Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    return ImageFont.truetype(str(font_path), font_size)


def _wrap_caption(caption: str, *, font: "ImageFont.FreeTypeFont", max_width: int, max_lines: int) -> list[str]:
    """Wrap at word boundaries and truncate excess lines with an ellipsis.

    A word wider than `max_width` pixels remains intact unless it falls on a truncated line.
    `max_lines` must be positive.
    """
    lines: list[str] = []
    current = ""
    for word in caption.split():
        candidate = word if not current else f"{current} {word}"
        if font.getlength(candidate) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and font.getlength(lines[-1] + "…") > max_width:
            lines[-1] = lines[-1][:-1]
        lines[-1] = lines[-1] + "…"
    return lines


def append_caption_band(
    video_thwc: at.UInt8[np.ndarray, "frames height width 3"],
    caption: str,
    *,
    font_size: int = 22,
    max_lines: int = 3,
) -> at.UInt8[np.ndarray, "frames captioned_height width 3"]:
    """Append a black band with `caption` drawn on it below every frame of a video.

    The band height depends on the caption, with at most `max_lines` lines and an ellipsis
    for omitted lines. Wrapping preserves whole words, so an overlong word may be clipped.
    """
    from PIL import Image
    from PIL import ImageDraw

    assert video_thwc.ndim == 4, f"expected rank 4 [T,H,W,3], got {video_thwc.shape}"
    assert video_thwc.shape[-1] == 3, f"expected RGB video, got {video_thwc.shape}"
    num_frames, _, width, _ = video_thwc.shape

    font = _label_font(font_size)
    horizontal_margin = 6
    line_height = font_size + 4
    lines = _wrap_caption(caption, font=font, max_width=width - 2 * horizontal_margin, max_lines=max_lines)
    band_height = line_height * max(1, len(lines)) + 8

    band = Image.new("RGB", (width, band_height), color=(0, 0, 0))
    draw = ImageDraw.Draw(band)
    for line_index, line in enumerate(lines):
        draw.text((horizontal_margin, 4 + line_index * line_height), line, fill=(255, 255, 255), font=font)

    band_thwc = np.repeat(np.asarray(band, dtype=np.uint8)[None], num_frames, axis=0)
    return np.concatenate([video_thwc, band_thwc], axis=1)


def offset_labels(offsets: Sequence[float], prefix: str) -> list[str]:
    """`"<prefix> -1.50 s"`-style labels, one per second-offset, with an explicit sign."""
    return [f"{prefix} {offset:+.2f} s" for offset in offsets]


def stamp_frame_labels(
    video_thwc: at.UInt8[np.ndarray, "frames height width 3"],
    labels: Sequence[str],
    *,
    font_size: int = 20,
) -> at.UInt8[np.ndarray, "frames height width 3"]:
    """Return a copy of the video with `labels[t]` drawn on a black box in frame t's top-left corner.

    Used to stamp each frame's time offset, so a paused player shows which frame of the
    conditioning history or of the prediction is on screen.
    """
    from PIL import Image
    from PIL import ImageDraw

    assert video_thwc.ndim == 4, f"expected rank 4 [T,H,W,3], got {video_thwc.shape}"
    assert video_thwc.shape[-1] == 3, f"expected RGB video, got {video_thwc.shape}"
    if len(labels) != video_thwc.shape[0]:
        raise ValueError(f"Got {len(labels)} labels for a video of {video_thwc.shape[0]} frames.")

    font = _label_font(font_size)
    padding = 4
    stamped = np.empty_like(video_thwc)
    for frame_index, label in enumerate(labels):
        frame = Image.fromarray(video_thwc[frame_index])
        draw = ImageDraw.Draw(frame)
        text_width = math.ceil(font.getlength(label))
        draw.rectangle((0, 0, text_width + 2 * padding, font_size + 2 * padding), fill=(0, 0, 0))
        draw.text((padding, padding - 2), label, fill=(255, 255, 255), font=font)
        stamped[frame_index] = np.asarray(frame, dtype=np.uint8)
    return stamped


def log_first_batch_videos(
    batch: dict[str, Any],
    *,
    prediction_fps: int,
    observation_history_offsets: Sequence[float],
    prediction_reconstruction: at.UInt8[np.ndarray, "frames height width 3"] | None = None,
) -> None:
    """Log observation/prediction composites (and optional VAE reconstruction) at step 0.

    Expects a batch containing:
      - `observation_video`: [B, 3, T_history, H, W] in [-1, 1] — the conditioning history at
        `observation_history_offsets` (seconds, ascending), ending on the current observation
        frame. Logged as a clip with each frame stamped with its offset; a single-frame
        observation is logged as an image.
      - `prediction_video`:  [B, 3, T, H, W] in [-1, 1] — T future frames, absent
        when the dataset ships precomputed `video_latents` instead of pixels.

    `prediction_reconstruction`, when given, is the first sample's VAE reconstruction.
    """
    logs: dict[str, Any] = {}

    obs_video = batch.get("observation_video")
    if obs_video is not None:
        obs_thwc = composite_video_to_uint8_thwc(first_local_batch_element(obs_video))
        if obs_thwc.shape[0] != len(observation_history_offsets):
            raise ValueError(
                f"observation_video carries {obs_thwc.shape[0]} frames but the model conditions on "
                f"{len(observation_history_offsets)} history offsets {tuple(observation_history_offsets)}."
            )
        if obs_thwc.shape[0] == 1:
            logs["first_batch/observation_video"] = wandb.Image(obs_thwc[0])
        else:
            stamped_history = stamp_frame_labels(obs_thwc, offset_labels(observation_history_offsets, "history"))
            logs["first_batch/observation_video"] = wandb.Video(
                video_to_wandb_tensor(stamped_history), fps=prediction_fps, format="mp4"
            )

    pred_video = batch.get("prediction_video")
    if pred_video is not None:
        logs["first_batch/prediction_video_gt"] = wandb.Video(
            video_to_wandb_tensor(composite_video_to_uint8_thwc(first_local_batch_element(pred_video))),
            fps=prediction_fps,
            format="mp4",
        )

    if prediction_reconstruction is not None:
        assert prediction_reconstruction.ndim == 4
        assert prediction_reconstruction.shape[-1] == 3
        logs["first_batch/prediction_video_vae_reconstruction"] = wandb.Video(
            video_to_wandb_tensor(prediction_reconstruction),
            fps=prediction_fps,
            format="mp4",
        )

    if logs:
        wandb.log(logs, step=0)
        logging.info(f"Logged {len(logs)} first-batch video artifacts to wandb")


def log_first_batch_diagnostics(
    critic_state: _training_utils.TrainState,
    batch: dict[str, Any],
    *,
    mesh: jax.sharding.Mesh,
) -> None:
    """Log raw first-batch videos and the optional frozen-VAE reconstruction.

    The VAE reconstruction runs on every process because its parameters are FSDP-sharded; only
    process zero writes media. Batches containing only precomputed latents have no supported
    single-sample reconstruction path and therefore log no reconstruction.
    """
    model = nnx.merge(critic_state.model_def, critic_state.params)
    if not hasattr(model, "vae_reconstruct_composite_video"):
        return
    assert model.config.prediction_video_offsets
    prediction_fps = round(1.0 / model.config.prediction_video_offsets[0])

    if "prediction_video" not in batch:
        return

    prediction_reconstruction = None
    if model.config.backbone.vae_include_decoder:
        with _sharding.set_mesh(mesh):

            @jax.jit
            def _vae_reconstruct(
                params: nnx.State,
                video: at.Float[at.Array, "*b 3 frames height width"],
            ) -> at.Float[at.Array, "*b 3 frames height width"]:
                reconstructed_model = nnx.merge(critic_state.model_def, params)
                return reconstructed_model.vae_reconstruct_composite_video(video)

            observation_frames = batch["observation_video"].shape[2]
            composite_video = jnp.concatenate(
                (batch["observation_video"][0:1], batch["prediction_video"][0:1]),
                axis=2,
            )
            reconstructed = _vae_reconstruct(critic_state.params, composite_video)[:, :, observation_frames:]
            prediction_reconstruction = composite_video_to_uint8_thwc(np.asarray(jax.device_get(reconstructed))[0])

    if jax.process_index() == 0:
        log_first_batch_videos(
            batch,
            prediction_fps=prediction_fps,
            observation_history_offsets=model.config.obs_history_offsets,
            prediction_reconstruction=prediction_reconstruction,
        )
