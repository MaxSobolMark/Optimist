"""One tiny training, restore and inference comparison for scripts.release.matrix."""

import contextlib
import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock

from flax import nnx
import gcsfs
import jax
import numpy as np

import optimist.training.checkpoints as _ckpt
import optimist.training.config as _config
import optimist.training.config.configs.ltx as _ltx
import optimist.training.init_state as _init
import optimist.training.sharding as _sharding
import optimist.training.utils as _utils
import optimist.training.weight_loaders as _loaders
import optimist.video_prediction.joint.model as _model
import optimist.video_prediction.joint.model_testing as _testing
import optimist.video_prediction.joint.pdd as _pdd
import optimist.video_prediction.joint.umi_proprio as _umi
import optimist_core.array_typing as at
import optimist_core.normalize as _normalize
from scripts import train_value_function as _trainer
from scripts.release.restart_worker import _digest
from scripts.release.restart_worker import _SyntheticQueue


def _tiny(recipe: _config.TrainConfig, root: Path) -> _config.TrainConfig:
    model = recipe.model
    metadata = Path(_testing.make_tiny_metadata(root, latent_channels=model.backbone.latent_channels))
    fields = json.loads(metadata.read_text())
    fields["backbone_kwargs"]["text_context_length"] = model.backbone.text_context_length
    metadata.write_text(json.dumps(fields))
    changes: dict[str, Any] = {
        "model.backbone.backbone_kwargs_path": str(metadata),
        "model.backbone.vae_params_path": str(root / "unused-vae"),
        "model.backbone.text_dim": 64,
    }
    if model.backbone_feature_depth is not None:
        changes["model.backbone_feature_depth"] = 2
    if model.mot_config is not None:
        changes["model.mot_config.experts"] = tuple(
            dataclasses.replace(e, num_layers=2) for e in model.mot_config.experts
        )
    state = model.expert_history.state
    if state is not None and state.scaling_path is not None:
        path = str(root / "history.json")
        ones = np.ones(state.layout.feature_dim, dtype=np.float32)
        _umi.write_expert_umi_proprio_statistics(
            path,
            layout=state.layout,
            norm_stats=_normalize.NormStats(mean=ones * 0, std=ones, q01=-ones, q99=ones),
            samples_per_source={(0,): 4},
            catalog_id="synthetic",
            norm_stats_path="synthetic",
            valid_counts=np.full(state.layout.feature_dim, 4, dtype=np.int64),
        )
        changes["model.expert_history.state.scaling_path"] = path
    if _pdd.distills(model.pdd):
        changes["model.pdd.negative_text_embeddings_path"] = str(root / "negative.npy")
    return _config.override(
        recipe,
        name=recipe.name,
        batch_size=4,
        fsdp_devices=1,
        tpu_run=False,
        weight_loader=_loaders.NoOpWeightLoader(),
        **changes,
    )


def _state(state: _utils.TrainState) -> dict:
    result = {
        "step": int(state.step),
        "params": _digest(nnx.to_pure_dict(state.params)),
        "optimizer": _digest(state.opt_state),
    }
    if state.ema_params is not None:
        result["ema"] = _digest(nnx.to_pure_dict(state.ema_params))
    return result


def _predict(model: _model.JointVideoModel, batch: dict, rng: jax.Array):
    future = batch["video_latents"]
    data = dict(batch, observation_video=batch["observation_latents"])
    if model.config.predict_actions:
        return model.generate_actions(
            data,
            rng=rng,
            future_video_latents=future,
            classifier_free_guidance_scale=0.0,
            num_inference_steps_override=2,
        )
    if model.config.value_function_config is not None:
        obs = SimpleNamespace(
            **{k: data[k] for k in ("observation_video", "state", "text_embeddings", "text_embeddings_mask")}
        )
        return model.compute_value(obs, future_video_latents=future, rng=rng, camera_present=batch["camera_present"])
    return model.generate_latents(
        data,
        rng=rng,
        max_videos=2,
        classifier_free_guidance_scale=0.0,
        zero_action_guidance_scale=0.0,
        cache_observation_conditioning=True,
        num_inference_steps_override=None if model.config.backbone.validation_solver == "pdd" else 2,
    ).predicted


def _run(config: _config.TrainConfig, root: Path) -> dict:
    if jax.default_backend() != "cpu" or jax.device_count() != 1:
        raise ValueError("Run each recipe on one CPU device.")
    mesh = _sharding.make_mesh(1)
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    queue = _SyntheticQueue(config, sharding, None)
    # The shape probe supplies zero-filled masks. Exercise both prompt tokens and padding.
    text_mask = np.ones(queue.template["text_embeddings_mask"].shape, dtype=bool)
    text_mask[:, text_mask.shape[1] // 2 :] = False
    queue.template["text_embeddings_mask"] = jax.device_put(text_mask, sharding)
    if "latent_text_masks" in queue.template:
        latent_masks = np.zeros(queue.template["latent_text_masks"].shape, dtype=bool)
        latent_masks[:, 0] = text_mask
        queue.template["latent_text_masks"] = jax.device_put(latent_masks, sharding)
    if config.data.mask_value_loss_on_truncation:
        queue.template["value_loss_mask"] = jax.device_put(np.array([True, False, True, True]), sharding)
    inputs = iter(queue)
    key = jax.random.key(config.seed)
    initialized = _init.init_train_state(config, key, mesh, resume=False)
    state = initialized.train_state
    batch = next(inputs)
    report = {"initial": _state(state), "batch": _digest(batch)}
    teacher = {}
    if _pdd.distills(config.model.pdd):
        length = batch["text_embeddings"].shape[-2]
        np.save(root / "negative.npy", np.random.default_rng(123).normal(size=(length, 64)).astype(np.float32))
        np.save(root / "negative.mask.npy", np.ones(length, bool))
        with _sharding.set_mesh(mesh):
            graph, params = nnx.split(nnx.merge(state.model_def, state.params).build_pdd_teacher_backbone())
        teacher = {"pdd_teacher_graphdef": graph, "pdd_teacher_state": params}

    schedule = config.lr_schedule.create()
    grad = initialized.sharding.params.filter(config.trainable_filter)

    @jax.jit
    def train(state, batch, rng):
        return _trainer.value_function_train_step(
            config, schedule, state, batch, rng, gradient_sharding=grad, **teacher
        )

    # The trainer labels checkpoints with the zero-based index of the last completed update.
    for i in range(2):
        key, step_key = jax.random.split(key)
        with _sharding.set_mesh(mesh):
            state, metrics = train(state, batch, step_key)
        report[f"update_{i}"] = _state(state)
        report[f"metrics_{i}"] = _digest(metrics)
        queue.acknowledge_consumed_batch()
        batch = next(inputs)
    if report["initial"]["params"] == report["update_1"]["params"]:
        raise ValueError("Training left all model parameters unchanged after two updates.")
    directory = str(root / "checkpoint")
    manager, _ = _ckpt.initialize_checkpoint_dir(directory, keep_period=None, overwrite=False, resume=False)
    with contextlib.closing(manager):
        if not _ckpt.save_training_state(manager, critic_state=state, data_loader=queue, step=1, next_rng=key):
            raise RuntimeError("Orbax declined the checkpoint.")
        _ckpt.finish_training_state(manager, step=1)
    shape = _init.init_train_state(config, key, mesh, resume=True)
    with contextlib.closing(_ckpt.open_checkpoint_manager(directory)) as reader:
        restored = _ckpt.restore_state(
            reader, shape.train_state, step=1, model_config=config.model, state_sharding=shape.sharding
        )
        resumed_key = _ckpt.restore_training_rng(reader, 1)
    expected = report["update_1"]
    if expected["step"] != 2 or _state(restored) != expected:
        raise ValueError("Restored state differs from training after two updates.")
    if resumed_key is None or not np.array_equal(jax.random.key_data(key), jax.random.key_data(resumed_key)):
        raise ValueError("Restored RNG differs from training.")
    serving = _ckpt.restore_model(config, directory, 1, mesh, key)
    report["serving"] = _digest(nnx.to_pure_dict(nnx.state(serving)))
    if report["serving"] != expected.get("ema", expected["params"]):
        raise ValueError("Serving weights differ from the expected checkpoint weights.")
    with _sharding.set_mesh(mesh):
        uninterrupted, metrics = train(state, batch, jax.random.split(key)[1])
        resumed, resumed_metrics = train(restored, batch, jax.random.split(resumed_key)[1])
        report["resumed"] = _state(resumed)
        report["resumed_metrics"] = _digest(resumed_metrics)
        if _state(uninterrupted) != report["resumed"] or _digest(metrics) != report["resumed_metrics"]:
            raise ValueError("Next training update differs after checkpoint restore.")
        graph, params = nnx.split(serving)

        @jax.jit
        def predict(weights, inputs):
            return _predict(nnx.merge(graph, weights), inputs, jax.random.key(19))

        report["inference"] = _digest(predict(params, batch))
    return report


if __name__ == "__main__":
    name, path = sys.argv[1:]
    root = Path(path)
    recipe = next(c for c in _ltx.CONFIGS if c.name == name)
    with (
        mock.patch.object(gcsfs.GCSFileSystem, "__init__", side_effect=PermissionError("Offline check attempted GCS")),
        mock.patch.object(_model.JointVideoModel, "encode_obs_latents", lambda self, observations: observations),
        at.disable_typechecking(),
    ):
        report = _run(_tiny(recipe, root), root)
    (root / "result.json").write_text(json.dumps(report))
    print("Verified", name, flush=True)
