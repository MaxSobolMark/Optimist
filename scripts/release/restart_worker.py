"""Run one process of the offline LTX restart check. Invoked by scripts.release.restart."""

from collections.abc import Iterator
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock

from flax import nnx
import gcsfs
import jax
import jax.numpy as jnp
import numpy as np

import optimist.training.config as _config
import optimist.training.config.configs.ltx as _ltx
import optimist.training.config.data_config_utils as _config_utils
import optimist.training.config_validation as _config_validation
import optimist.training.data_loader as _data_loader
import optimist.training.utils as _utils
import optimist.training.validation as _validation
import optimist.training.weight_loaders as _weight_loaders
import optimist.video_prediction.joint.model as _model
import optimist.video_prediction.joint.model_testing as _testing
import optimist_core.array_typing as at
from optimist_data.data_config import normalization_scheme_of
import optimist_data.latent_queue as _latent_queue
import optimist_data.lerobot_loader as _lerobot_loader
from scripts import probe_peak_hbm as _probe
from scripts import train_value_function as _trainer
from scripts.train_value_function import _compile_train_steps


def _tiny_config(directory: Path, stage: str, split: int, *, plots: bool) -> _config.TrainConfig:
    if not _ltx.CONFIGS:
        raise RuntimeError("Install the MaxDiffusion extra to run the restart check.")
    recipe = next(c for c in _ltx.CONFIGS if c.name == _ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME)
    if recipe.ema_decay is None or recipe.latent_queue is None or recipe.resume_partial_restore:
        raise ValueError("This check needs full-state restore of an EMA trainer fed by a latent queue.")
    backbone = recipe.model.backbone
    path = Path(_testing.make_tiny_metadata(directory, latent_channels=backbone.latent_channels))
    # Keep the recipe's prompt packing even though the tiny transformer is narrower.
    metadata = json.loads(path.read_text())
    metadata["backbone_kwargs"]["text_context_length"] = backbone.text_context_length
    path.write_text(json.dumps(metadata))
    return _config.override(
        recipe,
        name=recipe.name,
        weight_loader=_weight_loaders.NoOpWeightLoader(),
        batch_size=4,
        fsdp_devices=1,
        tpu_run=False,
        slurm_run=False,
        checkpoint_base_dir=str(directory),
        checkpoint_dir_override=str(directory / "checkpoint"),
        resume=stage == "resume",
        overwrite=False,
        num_train_steps=split if stage == "prefix" else 5,
        num_workers=0,
        wandb_enabled=False,
        log_interval=4,
        save_interval=2,
        latent_queue=dataclasses.replace(
            recipe.latent_queue,
            root=str(directory / "queue"),
            num_consumer_hosts=1,
            steps_per_bundle=2,
            min_poll_seconds=0.01,
            max_poll_seconds=0.05,
        )
        if plots
        else recipe.latent_queue,
        plot_interval=2 if plots else 100,
        validation_mode="video_only" if plots else "disabled",
        num_val_trajectories=1 if plots else 0,
        val_video_gen_interval=2,
        **{
            "model.backbone.text_dim": 64,
            "model.backbone.backbone_kwargs_path": str(path),
            "model.backbone.vae_params_path": str(directory / "unused-vae"),
            "model.backbone.validation_num_steps": 2,
        },
    )


class _SyntheticQueue:
    """Serve distinct deterministic batches indexed by update, independent of the trainer's RNG."""

    dataset_size = None

    def __init__(self, config: _config.TrainConfig, sharding: jax.sharding.NamedSharding, resume_step: int | None):
        self.seed = config.seed
        # Checkpoint labels are zero-based indices of the last update performed.
        self.index = 0 if resume_step is None else resume_step + 1
        self.template = _probe.build_dummy_batch(config.model, config.batch_size, sharding)
        cameras = np.ones((config.batch_size, 3), dtype=bool)
        cameras[1, 2] = False
        self.template["camera_present"] = jax.device_put(cameras, sharding)

    def __iter__(self) -> Iterator[dict[str, jax.Array]]:
        while True:
            batch = dict(self.template)
            for field, (name, value) in enumerate(sorted(batch.items())):
                if jnp.issubdtype(value.dtype, jnp.floating) and name != "fps":
                    noise = np.random.default_rng((self.seed + self.index) * 1000 + field).uniform(
                        -0.1, 0.1, value.shape
                    )
                    batch[name] = jnp.asarray((np.asarray(value, dtype=np.float32) + noise).astype(value.dtype))
            yield batch

    def data_config(self) -> SimpleNamespace:
        return SimpleNamespace(norm_stats=None, asset_id=None)

    def acknowledge_consumed_batch(self) -> None:
        self.index += 1

    def close(self) -> None:
        pass


def _publish_batches(config: _config.TrainConfig, sharding: jax.sharding.NamedSharding) -> None:
    """Publish all five updates once. A split after two ends a bundle, one or three ends inside it."""
    source = _SyntheticQueue(config, sharding, None)
    batches = iter(source)
    writer = _latent_queue.LatentBundleWriter(config.latent_queue, "restart")
    for count in (2, 2, 1):
        steps = []
        for _ in range(count):
            steps.append(next(batches))
            source.acknowledge_consumed_batch()
        writer.write(
            jax.tree.map(lambda *arrays: np.concatenate(arrays), *steps),
            {
                "encoding_fingerprint": config.video_latent_encoding_fingerprint,
                "samples_per_step": config.batch_size,
                "num_steps": count,
                "normalization_scheme": normalization_scheme_of(config.data),
                "state_history_contract": config.model.expert_state_history_contract,
            },
        )


def _digest(tree: Any) -> str:
    result = hashlib.sha256()
    leaves = jax.tree_util.tree_leaves_with_path(tree)
    if not leaves:
        raise ValueError("Expected a non-empty tree.")
    for path, leaf in leaves:
        array = np.asarray(leaf)
        key = jax.tree_util.keystr(path)
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite tensor at {key}")
        result.update(json.dumps((key, str(array.dtype), array.shape)).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def _state(state: _utils.TrainState) -> dict[str, Any]:
    return {
        "step": int(state.step),
        "params": _digest(nnx.to_pure_dict(state.params)),
        "optimizer": _digest(state.opt_state),
        "ema": _digest(state.ema_params),
    }


def _run(directory: Path, stage: str, split: int, *, plots: bool) -> None:
    if jax.default_backend() != "cpu" or jax.device_count() != 1:
        raise ValueError("Run the restart check on one CPU device.")
    config = _tiny_config(directory, stage, split, plots=plots)
    updates: list[dict[str, Any]] = []
    logged_generations: list[int] = []
    queue: _SyntheticQueue | _latent_queue.LatentQueueDataLoader | None = None
    create_training_loader = _data_loader.create_data_loader_for_training

    def record_log(metrics: dict, *, step: int) -> None:
        if "train/video_l1" in metrics:
            logged_generations.append(step)

    def create_loader(
        cfg: _config.TrainConfig,
        *,
        sharding: jax.sharding.NamedSharding,
        resume_step: int | None,
        resume_cursor: dict[str, Any] | None = None,
    ):
        nonlocal queue
        expected = split - 1 if stage == "resume" else None
        if resume_step != expected:
            raise ValueError(f"{stage} expected checkpoint {expected}, got {resume_step}.")
        # Keep the plain command compatible with historical baseline reports. The plot matrix
        # also exercises the real training loader, including replay after a fresh process starts.
        if plots:
            if stage != "resume":
                _publish_batches(cfg, sharding)
            elif resume_cursor is None:
                raise ValueError("Missing latent queue cursor.")
            queue, coordinator = create_training_loader(
                cfg, sharding=sharding, resume_step=resume_step, resume_cursor=resume_cursor
            )
            return queue, coordinator
        if resume_cursor is not None:
            raise ValueError("Synthetic batches have no external queue cursor.")
        queue = _SyntheticQueue(cfg, sharding, resume_step)
        return queue, None

    def instrument(*args, **kwargs):
        steps = _compile_train_steps(*args, **kwargs)

        def update(state: _utils.TrainState, batch: dict, rng: jax.Array):
            # The train step donates its input buffers, so fingerprint them before dispatch.
            before = _state(state)
            if queue is None:
                raise RuntimeError("Trainer started without the synthetic queue.")
            new_state, metrics = steps.critic_step(state, batch, rng)
            updates.append(
                {
                    "batch_id": before["step"] if plots else queue.index,
                    "batch": _digest(batch),
                    "key": jax.random.key_data(rng).tolist(),
                    "before": before,
                    "after": _state(new_state),
                    "metrics": _digest(metrics),
                }
            )
            return new_state, metrics

        def validate(state: _utils.TrainState, batch: dict, rng: jax.Array):
            # Stand in for raw observations and the VAE. Still consume the trainer's key and run the sampler.
            metrics = steps.video_generation_metrics(
                state, dict(batch, observation_video=batch["observation_latents"]), rng
            )
            updates[-1]["validation_key"] = jax.random.key_data(rng).tolist()
            updates[-1]["validation"] = _digest(metrics)
            return metrics

        return dataclasses.replace(steps, critic_step=update, video_generation_metrics=validate)

    def plot(_config, *, rng: jax.Array, step: int, **kwargs):
        # Stand in for video rendering. Consume a draw and record what the next train step would draw.
        if step != updates[-1]["batch_id"] or "plot_key" in updates[-1]:
            raise ValueError(f"Unexpected plot at step {step}.")
        next_rng, plot_rng = jax.random.split(rng)
        updates[-1]["plot_key"] = jax.random.key_data(plot_rng).tolist()
        updates[-1]["post_plot_key"] = jax.random.key_data(jax.random.split(next_rng)[1]).tolist()
        return 1, next_rng

    with (
        mock.patch.object(_config_utils, "plot_validation_data_factory", return_value=mock.Mock()),
        mock.patch.object(
            _lerobot_loader, "build_validation_datasets", return_value=SimpleNamespace(value=None, video_samples=[0])
        ),
        mock.patch.object(_validation, "generate_joint_video_validation_logs_over_durations", plot),
        mock.patch.object(gcsfs.GCSFileSystem, "__init__", side_effect=PermissionError("Offline check attempted GCS")),
        mock.patch.object(type(config.data), "create", return_value=SimpleNamespace(norm_stats=None, asset_id=None)),
        mock.patch.object(_data_loader, "create_data_loader_for_training", create_loader),
        # Only this fixture supplies mock pixels to generation. Real latent queues fail the input check.
        mock.patch.object(_config_validation, "_validate_generation_inputs", return_value=None),
        mock.patch.object(_model.JointVideoModel, "encode_obs_latents", lambda self, observations: observations),
        mock.patch.object(_trainer, "_compile_train_steps", instrument),
        mock.patch.object(_trainer, "wandb", SimpleNamespace(log=record_log)),
        at.disable_typechecking(),
    ):
        _trainer.main(config)
    expected_generations = [update["batch_id"] for update in updates if "validation" in update]
    if logged_generations != expected_generations:
        raise RuntimeError(f"Expected generation logs at {expected_generations}, got {logged_generations}.")
    if queue is None or not (directory / "checkpoint" / str(config.num_train_steps - 1)).is_dir():
        raise RuntimeError(f"Missing final checkpoint in {stage}")
    if plots:
        retained = list((directory / "queue").glob("payload-*/*"))
        expected = 3 - split // 2 if stage == "prefix" else 0
        if len(retained) != expected:
            raise RuntimeError(f"Expected {expected} retained bundles in {stage}, got {retained}")
    elif queue.index != config.num_train_steps:
        raise RuntimeError(f"Missing final acknowledgement in {stage}")
    (directory / f"{stage}.json").write_text(json.dumps(updates))


if __name__ == "__main__":
    _run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), plots=sys.argv[4] == "plots")
