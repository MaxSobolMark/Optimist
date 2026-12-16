# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
"""Side-by-side video-prediction comparison between two trained models.

Loads two checkpoints sequentially and logs predicted-vs-ground-truth videos
for the same validation samples. The data factory, model inputs and normalization
must agree. Both passes start from the same key so each sample gets matched noise.

For full-depth joint video recipes that rely on a latent producer, supply
`--include-vae --text-embeddings-dir PATH` with a matching precomputed prompt
store. See docs/release/verification.md for asset and device requirements.

Usage:
    uv run scripts/compare_video_validation.py \\
        --model-a.config-name=<configA> \\
        --model-a.checkpoint-dir=<seed_dirA> --model-a.step=<stepA> \\
        --model-b.config-name=<configB> \\
        --model-b.checkpoint-dir=<seed_dirB> --model-b.step=<stepB> \\
        --num-trajectories=20 --fps=8
"""

import dataclasses
import functools
import gc
import logging
import platform
from typing import Any

import etils.epath as epath
import jax
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import tyro
import wandb

import optimist.training.checkpoints as _checkpoints
import optimist.training.config as _config
import optimist.training.config.data_config_utils as _data_config_utils
import optimist.training.config_validation as _config_validation
import optimist.training.logging_utils as _logging
import optimist.training.sharding as sharding
import optimist.training.validation as _validation
import optimist_core.array_typing as at
from optimist_data import lerobot_loader as _lerobot_loader


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """One side of the comparison."""

    config_name: str
    # Path to the seed dir (parent of `<step>/`), e.g.
    # /work/project/checkpoints/<config>/<exp>/<seed>
    checkpoint_dir: str
    step: int
    # Optional panel and W&B label. By default panels show the side and step, W&B keys use config_name.
    label: str | None = None

    def resolved_label(self) -> str:
        return self.label or self.config_name


@dataclasses.dataclass(frozen=True)
class CompareArgs:
    model_a: ModelSpec
    model_b: ModelSpec
    num_trajectories: int = 20
    fps: int = 8
    seed: int = 0
    # Enable the frozen encoder and decoder on both models when omitted during latent training.
    include_vae: bool = False
    # Shared precomputed prompt store for joint datasets with independent discovery.
    text_embeddings_dir: str | None = None
    # Use a smaller single-host mesh than the training pod.
    fsdp_devices: int | None = None
    wandb_enabled: bool = True
    wandb_project: str = "optimist"
    # If None, auto-derived from labels + steps.
    wandb_run_name: str | None = None
    key_prefix: str = "compare"
    # Inference overrides applied to both models' generation (None => each config's own value).
    # cfg_scale<=0 disables classifier-free guidance (single forward pass per step).
    cfg_scale: float | None = None
    num_denoising_steps: int | None = None


def _comparison_config(config: _config.TrainConfig, args: CompareArgs) -> _config.TrainConfig:
    data = config.data
    if args.text_embeddings_dir is not None:
        if not isinstance(data, _config.JointLeRobotDataConfig):
            raise ValueError("--text-embeddings-dir requires a joint LeRobot validation recipe.")
        data = _data_config_utils.with_validation_embeddings(data, args.text_embeddings_dir)
    return _config.override(
        config,
        name=config.name,
        data=data,
        validate_only=True,
        validation_mode="video_only",
        num_val_trajectories=args.num_trajectories,
        fsdp_devices=config.fsdp_devices if args.fsdp_devices is None else args.fsdp_devices,
        **({"model.include_vae": True, "model.backbone.vae_include_decoder": True} if args.include_vae else {}),
    )


def _require_matching_inputs(cfg_a: _config.TrainConfig, cfg_b: _config.TrainConfig) -> None:
    """One transformed sample must be valid for both models, including its prompt slots and action units."""
    if cfg_a.data != cfg_b.data or (not cfg_a.data.assets.assets_dir and cfg_a.assets_dirs != cfg_b.assets_dirs):
        raise ValueError("Comparison requires matching data factories and normalization assets.")
    fields = (
        "pred_num_frames",
        "pixel_height",
        "pixel_width",
        "obs_num_frames",
        "num_cameras",
        "prediction_video_offsets",
        "obs_history_offsets",
        "action_dim",
        "action_horizon",
        "video_conditioning_action_horizon",
        "expert_history",
        "num_latent_text_slots",
        "latent_prompt_frame_offsets",
        "text_seq_len",
        "text_dim",
        "raw_video_input_dtype",
    )
    mismatches = []
    for field in fields:
        value_a = getattr(cfg_a.model, field)
        value_b = getattr(cfg_b.model, field)
        if value_a != value_b:
            mismatches.append(f"{field}: A={value_a!r} vs B={value_b!r}")
    if mismatches:
        raise ValueError(
            "Comparison requires matching video geometry and conditioning inputs. Mismatches:\n  "
            + "\n  ".join(mismatches)
        )
    if cfg_a.fsdp_devices != cfg_b.fsdp_devices or cfg_a.tensor_parallelism != cfg_b.tensor_parallelism:
        raise ValueError("Comparison requires the same fsdp_devices and tensor_parallelism for both models.")


def _materialise_validation_samples(cfg: _config.TrainConfig, num_trajectories: int) -> list[dict[str, Any]]:
    """Pull the entire video_only validation iterator into host RAM as a list.

    Materialising once ensures both models iterate identical (trajectory, start)
    samples in identical order.
    """
    model_config = cfg.model
    data_config = _data_config_utils.plot_validation_data_factory(cfg).create(cfg.assets_dirs, model_config)
    val_set = _lerobot_loader.build_validation_datasets(
        data_config,
        action_horizon=model_config.action_horizon,
        num_trajectories=num_trajectories,
        mode="video_only",
    )
    if val_set.video_samples is None:
        raise ValueError("No video_samples dataset built; check `validation_mode=video_only` support on the config.")
    samples = list(val_set.video_samples)
    if not samples:
        raise ValueError("No validation samples available for comparison.")
    logging.info(f"Materialised {len(samples)} validation samples across up to {num_trajectories} trajectories.")
    return samples


_LABEL_MARGIN = 4  # Clear the green border around the observation intro.


def _panel_label_patch(spec: ModelSpec, side: str, *, width: int, height: int) -> np.ndarray:
    """Fit the full label to the prediction panel before either checkpoint is restored."""
    text = spec.label if spec.label is not None else f"{side} step {spec.step}"
    if not text.strip() or not text.isprintable():
        raise ValueError(f"Model {side} needs a nonblank, single-line label.")
    for size in range(max(16, width // 18), 13, -1):
        font = PIL.ImageFont.load_default(size=size)
        left, top, right, bottom = font.getbbox(text)
        pad = max(3, size // 4)
        patch_width = right - left + 2 * pad
        patch_height = bottom - top + 2 * pad
        if patch_width + 2 * _LABEL_MARGIN <= width and patch_height + 2 * _LABEL_MARGIN <= height:
            patch = PIL.Image.new("RGB", (patch_width, patch_height))
            PIL.ImageDraw.Draw(patch).text((pad - left, pad - top), text, fill="white", font=font)
            return np.asarray(patch)
    raise ValueError(f"Model {side} label does not fit the {width}x{height} panel. Choose a shorter label.")


def _generate_per_trajectory_grids(
    model: Any,
    samples: list[dict[str, Any]],
    *,
    label_patch: np.ndarray,
    rng: at.KeyArrayLike,
    fps: int,
    mesh: jax.sharding.Mesh,
    cfg_scale: float | None,
    num_denoising_steps: int | None,
) -> tuple[dict[tuple[str, int], list[np.ndarray]], dict[tuple[str, int], str]]:
    """For each sample, generate the predicted-vs-GT grid; group by trajectory.

    Trajectories are keyed by `(repo_id, traj_idx)`: JointLeRobotDataset numbers
    each sub-dataset's `_validation_traj_idx` from 0, so the bare index collides
    across sub-datasets (e.g. RoboCOIN vs AgiBot) and would otherwise merge two
    physically distinct episodes into one stitched video.

    Returns:
        grids_by_traj: {(repo_id, traj_idx): [grid_for_start_0, grid_for_start_1, ...]}
        traj_meta:     {(repo_id, traj_idx): seen_or_unseen}
    """
    pause_frames = max(1, round(0.5 * fps))
    grids_by_traj: dict[tuple[str, int], list[np.ndarray]] = {}
    traj_meta: dict[tuple[str, int], str] = {}

    rows = sharding.data_parallel_width(mesh)
    with sharding.set_mesh(mesh):
        for sample_index, sample in enumerate(samples):
            batch = _validation.video_validation_batch(sample, text_mask_mode="dataset", substitute_actions=False)
            if rows > 1:
                batch = sharding.repeat_rows_to_count(batch, rows)
            seen_or_unseen, repo_id = _validation.seen_unseen_and_repo_id(sample)
            traj_idx = int(np.asarray(sample["_validation_traj_idx"]).flat[0])
            traj_key = (repo_id, traj_idx)
            if traj_key not in traj_meta:
                traj_meta[traj_key] = seen_or_unseen
                grids_by_traj[traj_key] = []

            output = model.generate_latents(
                batch,
                rng=jax.random.fold_in(rng, sample_index),
                max_videos=rows,
                classifier_free_guidance_scale=cfg_scale,
                num_inference_steps_override=num_denoising_steps,
                cache_observation_conditioning=model.config.backbone.validation_solver == "pdd",
            )
            # latents_to_videos_uint8 returns one [B, T, H, W, 3] array per camera; the joint video model
            # emits one composite camera. Keep row zero after distributing the batch over the mesh.
            videos_by_camera = model.latents_to_videos_uint8(output.predicted, obs_video=batch["observation_video"])
            composite_video_batch = videos_by_camera[0]  # camera 0: [B, T, H, W, 3]
            predicted = composite_video_batch[0]  # batch element 0: [T, H, W, 3]
            gt = _logging.composite_video_to_uint8_thwc(sample["prediction_video"][0])
            obs_last = _logging.composite_video_to_uint8_thwc(sample["observation_video"][0])[-1]
            intro = _validation.build_history_intro(obs_last[None], min_frames=pause_frames)
            grid = _validation.build_predicted_vs_gt_with_obs_intro(predicted, gt, intro)
            h, w = label_patch.shape[:2]
            grid[:, _LABEL_MARGIN : _LABEL_MARGIN + h, _LABEL_MARGIN : _LABEL_MARGIN + w] = label_patch
            grids_by_traj[traj_key].append(grid)
    return grids_by_traj, traj_meta


def _stitch_and_log(
    grids_a: dict[tuple[str, int], list[np.ndarray]],
    grids_b: dict[tuple[str, int], list[np.ndarray]],
    traj_meta: dict[tuple[str, int], str],
    *,
    label_a: str,
    label_b: str,
    step_a: int,
    step_b: int,
    fps: int,
    key_prefix: str,
) -> int:
    """For each trajectory, hstack A | B per start, time-concat, log to wandb."""
    num_logged = 0
    common_traj_keys = sorted(set(grids_a) & set(grids_b))
    only_in_a = set(grids_a) - set(grids_b)
    only_in_b = set(grids_b) - set(grids_a)
    if only_in_a or only_in_b:
        logging.warning(f"Trajectory id mismatch — only in A: {sorted(only_in_a)}, only in B: {sorted(only_in_b)}")

    for traj_key in common_traj_keys:
        starts_a = grids_a[traj_key]
        starts_b = grids_b[traj_key]
        if len(starts_a) != len(starts_b):
            logging.warning(
                f"Trajectory {traj_key}: start count differs (A={len(starts_a)}, B={len(starts_b)}); using min."
            )
        num_starts = min(len(starts_a), len(starts_b))
        if num_starts == 0:
            continue

        side_by_side = []
        for start_idx in range(num_starts):
            a_grid = starts_a[start_idx]
            b_grid = starts_b[start_idx]
            # Both panels are [T, 2H, W, 3] from the same geometry contract.
            assert a_grid.shape == b_grid.shape
            side_by_side.append(np.concatenate([a_grid, b_grid], axis=2))
        video_array = np.concatenate(side_by_side, axis=0)

        seen_or_unseen = traj_meta[traj_key]
        repo_id, traj_idx = traj_key
        wandb_key = (
            f"{key_prefix}/{seen_or_unseen}/{repo_id}/"
            f"episode_{traj_idx}__{label_a}_step{step_a}_vs_{label_b}_step{step_b}"
        )
        wandb.log(
            {wandb_key: wandb.Video(_logging.video_to_wandb_tensor(video_array), fps=fps, format="mp4")},
            commit=True,
        )
        num_logged += 1
    return num_logged


def main(args: CompareArgs) -> None:
    _logging.init_logging()
    logging.info(f"compare_video_validation on {platform.node()}")
    logging.info(f"A: {args.model_a}")
    logging.info(f"B: {args.model_b}")

    if args.num_trajectories <= 0:
        raise ValueError("--num-trajectories must be positive.")
    overrides = functools.partial(_comparison_config, args=args)
    cfg_a = _config.get_config(args.model_a.config_name, transform_before_validation=overrides)
    cfg_b = _config.get_config(args.model_b.config_name, transform_before_validation=overrides)
    _require_matching_inputs(cfg_a, cfg_b)
    _config_validation.validate_config(cfg_a)
    _config_validation.validate_config(cfg_b)

    mesh = sharding.make_mesh(cfg_a.fsdp_devices, cfg_a.tensor_parallelism)
    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    samples = _materialise_validation_samples(cfg_a, args.num_trajectories)
    height = min(sample["prediction_video"].shape[-2] for sample in samples)
    width = min(sample["prediction_video"].shape[-1] for sample in samples)
    patch_a = _panel_label_patch(args.model_a, "A", width=width, height=height)
    patch_b = _panel_label_patch(args.model_b, "B", width=width, height=height)

    label_a = args.model_a.resolved_label()
    label_b = args.model_b.resolved_label()
    run_name = args.wandb_run_name or (
        f"compare_{label_a}_step{args.model_a.step}_vs_{label_b}_step{args.model_b.step}"
    )
    if args.wandb_enabled:
        wandb.init(
            name=run_name,
            group="compare",
            project=args.wandb_project,
            config=_logging.json_safe(
                {
                    "model_a": dataclasses.asdict(args.model_a),
                    "model_b": dataclasses.asdict(args.model_b),
                    "num_trajectories": args.num_trajectories,
                    "fps": args.fps,
                    "seed": args.seed,
                    "config_a": dataclasses.asdict(cfg_a),
                    "config_b": dataclasses.asdict(cfg_b),
                }
            ),
        )
    else:
        wandb.init(mode="disabled")

    rng = jax.random.key(args.seed)

    logging.info(f"--- Generating videos for model A ({label_a} step {args.model_a.step}) ---")
    init_rng_a = jax.random.key(args.seed)
    model_a = _checkpoints.restore_model(cfg_a, args.model_a.checkpoint_dir, args.model_a.step, mesh, init_rng_a)
    grids_a, traj_meta_a = _generate_per_trajectory_grids(
        model_a,
        samples,
        label_patch=patch_a,
        rng=rng,
        fps=args.fps,
        mesh=mesh,
        cfg_scale=args.cfg_scale,
        num_denoising_steps=args.num_denoising_steps,
    )
    logging.info(f"  → {sum(len(v) for v in grids_a.values())} grids across {len(grids_a)} trajectories.")
    # Release model A's params + JIT caches before loading B.
    del model_a
    gc.collect()
    jax.clear_caches()

    logging.info(f"--- Generating videos for model B ({label_b} step {args.model_b.step}) ---")
    init_rng_b = jax.random.key(args.seed)
    model_b = _checkpoints.restore_model(cfg_b, args.model_b.checkpoint_dir, args.model_b.step, mesh, init_rng_b)
    # Both passes iterate identical samples in identical order, so traj_meta is
    # identical too; reuse traj_meta_a from the A pass and discard the B copy.
    grids_b, _ = _generate_per_trajectory_grids(
        model_b,
        samples,
        label_patch=patch_b,
        rng=rng,
        fps=args.fps,
        mesh=mesh,
        cfg_scale=args.cfg_scale,
        num_denoising_steps=args.num_denoising_steps,
    )
    logging.info(f"  → {sum(len(v) for v in grids_b.values())} grids across {len(grids_b)} trajectories.")
    del model_b
    gc.collect()
    jax.clear_caches()

    num_logged = _stitch_and_log(
        grids_a,
        grids_b,
        traj_meta_a,
        label_a=label_a,
        label_b=label_b,
        step_a=args.model_a.step,
        step_b=args.model_b.step,
        fps=args.fps,
        key_prefix=args.key_prefix,
    )
    logging.info(f"Logged {num_logged} side-by-side videos to wandb run '{run_name}'.")
    if args.wandb_enabled and wandb.run is not None:
        logging.info(f"wandb URL: {wandb.run.url}")
    wandb.finish()


if __name__ == "__main__":
    main(tyro.cli(CompareArgs))
