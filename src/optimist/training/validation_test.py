"""Tests for validation logging utilities."""

import dataclasses
import types
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import optimist.models.model as _model
import optimist.training.logging_utils as _logging_utils
import optimist.training.validation as _validation
import optimist.value_functions.base_value_functions as _value_fn
import optimist_core.array_typing as at

# Distinct from the zeros the stub sample carries, so a test can tell which chunk reached the
# video sampler.
_EXPERT_ACTION_VALUE = 7.0


def test_video_validation_playback_fps_spans_prediction_window():
    model_config = types.SimpleNamespace(
        pred_num_frames=16,
        prediction_video_offsets=tuple((frame_index + 1) * 3.0 / 16 for frame_index in range(16)),
    )

    assert _validation.video_validation_playback_fps(model_config) == pytest.approx(16 / 3)


class _TrainingLossModel(nnx.Module):
    def __init__(self, loss: float):
        self.loss = nnx.Param(jnp.asarray(loss, dtype=jnp.float32))

    def compute_loss(
        self,
        transition: _value_fn.Transition,
        *,
        train: bool,
        rng: at.KeyArrayLike,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        del train, rng
        assert transition.action is not None
        per_sample_loss = jnp.broadcast_to(self.loss.value, transition.action.shape[:1])
        return per_sample_loss, {"model_loss": self.loss.value}


class _TrainingLossIterator:
    def __init__(self, batches: tuple[dict[str, float], ...]):
        self._batches = iter(batches)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._batches)

    def close(self) -> None:
        self.closed = True


class _TrainingLossLoader:
    def __init__(self, batches: tuple[dict[str, float], ...]):
        self.iterator = _TrainingLossIterator(batches)
        self.acknowledged = 0

    def __iter__(self):
        return self.iterator

    def acknowledge_consumed_batch(self) -> None:
        self.acknowledged += 1


def test_training_loss_evaluation_step_takes_restored_params_not_train_state():
    model_def, params = nnx.split(_TrainingLossModel(3.0))
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    params_sharding = jax.tree.map(lambda _: replicated, params)
    step_fn = _validation.compile_training_loss_evaluation_step(
        model_def,
        params_sharding=params_sharding,
        data_sharding=replicated,
        replicated_sharding=replicated,
    )

    metrics = step_fn(
        params,
        {
            "state": jnp.zeros((2, 1), dtype=jnp.float32),
            "actions": jnp.zeros((2, 1, 1), dtype=jnp.float32),
        },
        jax.random.key(0),
    )

    np.testing.assert_allclose(np.asarray(metrics["loss"]), 3.0)
    np.testing.assert_allclose(np.asarray(metrics["model_loss"]), 3.0)


def test_nonfinite_training_check_allows_missing_gradient_norm():
    _logging_utils.raise_on_nonfinite_training_metrics({"loss": 1.0}, step=3)


def test_nonfinite_training_check_catches_available_gradient_norm():
    with pytest.raises(FloatingPointError, match=r"grad_norm.*step 3"):
        _logging_utils.raise_on_nonfinite_training_metrics({"loss": 1.0, "grad_norm": np.inf}, step=3)


def test_training_loss_batch_evaluation_averages_metrics_and_closes_iterator():
    loader = _TrainingLossLoader(({"value": 2.0}, {"value": 4.0}))
    params = nnx.state(_TrainingLossModel(0.0))

    def step_fn(restored_params, batch, rng):
        del rng
        assert restored_params is params
        return {"loss": jnp.asarray(batch["value"], dtype=jnp.float32)}

    metrics = _validation.evaluate_training_loss_batches(
        training_loss_step=step_fn,
        critic_params=params,
        data_loader=loader,
        num_batches=2,
        rng=jax.random.key(0),
        prepare_batch=lambda batch: batch,
    )

    np.testing.assert_allclose(metrics["loss"], 3.0)
    assert loader.acknowledged == 2
    assert loader.iterator.closed


def test_training_loss_batch_evaluation_closes_iterator_on_failure():
    loader = _TrainingLossLoader(({"value": 2.0},))
    params = nnx.state(_TrainingLossModel(0.0))

    def failing_step(restored_params, batch, rng):
        del restored_params, batch, rng
        raise RuntimeError("evaluation failed")

    with pytest.raises(RuntimeError, match="evaluation failed"):
        _validation.evaluate_training_loss_batches(
            training_loss_step=failing_step,
            critic_params=params,
            data_loader=loader,
            num_batches=1,
            rng=jax.random.key(0),
            prepare_batch=lambda batch: batch,
        )

    assert loader.acknowledged == 0
    assert loader.iterator.closed


@dataclasses.dataclass(frozen=True)
class _StubModelConfig:
    classifier_free_guidance_scale: float
    vae_temporal_downsample_factor: int = 4
    predict_actions: bool = False
    obs_history_offsets: tuple[float, ...] = (0.0,)
    prediction_video_offsets: tuple[float, ...] = ()
    backbone: Any = dataclasses.field(default_factory=lambda: types.SimpleNamespace(validation_solver="euler"))


class _StubVideoModel:
    """Minimal stand-in for a joint video-prediction model.

    `generate_latents` mirrors the real model's guidance resolution (an explicit
    scale wins, otherwise the config's) and records the scale each call would
    actually sample with.
    """

    def __init__(
        self,
        classifier_free_guidance_scale: float,
        num_predicted_frames: int,
        frame_size: int,
        *,
        predict_actions: bool = False,
    ):
        self.config = _StubModelConfig(
            classifier_free_guidance_scale=classifier_free_guidance_scale,
            predict_actions=predict_actions,
            prediction_video_offsets=tuple(0.25 * (index + 1) for index in range(num_predicted_frames)),
        )
        self.sampled_guidance_scales: list[float] = []
        self.actions_seen_by_generate_latents: list[np.ndarray] = []
        self.batches_seen_by_generate_latents: list[dict[str, Any]] = []
        self.generation_keys: list[np.ndarray] = []
        self.action_conditioning_durations: list[float | None] = []
        self.sample_actions_calls = 0
        self.expert_inputs: list[_value_fn.Transition] = []
        self._num_predicted_frames = num_predicted_frames
        self._frame_size = frame_size

    def generate_latents(
        self,
        batch: dict[str, Any],
        *,
        rng: Any,
        max_videos: int,
        backbone: Any | None = None,
        classifier_free_guidance_scale: float | None = None,
        num_inference_steps_override: int | None = None,
        action_conditioning_duration_seconds: float | None = None,
        cache_observation_conditioning: bool = False,
    ) -> types.SimpleNamespace:
        del backbone, num_inference_steps_override
        assert not cache_observation_conditioning, "only PDD students sample on the observation cache"
        self.sampled_guidance_scales.append(
            float(self.config.classifier_free_guidance_scale)
            if classifier_free_guidance_scale is None
            else float(classifier_free_guidance_scale)
        )
        self.generation_keys.append(np.asarray(jax.random.key_data(rng)))
        self.action_conditioning_durations.append(action_conditioning_duration_seconds)
        self.actions_seen_by_generate_latents.append(np.asarray(batch["actions"]))
        self.batches_seen_by_generate_latents.append(batch)
        return types.SimpleNamespace(predicted=np.zeros((1, 1, self._num_predicted_frames), dtype=np.float32))

    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        transition: _value_fn.Transition,
        **kwargs: Any,
    ) -> _model.Actions:
        """Return a recognizable non-zero chunk so the caller's substitution is observable."""
        del rng, kwargs
        if not self.config.predict_actions:
            raise ValueError("This stub has no action sampling head.")
        self.sample_actions_calls += 1
        self.expert_inputs.append(transition)
        batch_size = transition.observation.state.shape[0]
        actions = np.full((batch_size, self._num_predicted_frames, 7), _EXPERT_ACTION_VALUE, dtype=np.float32)
        return _model.Actions(actions=actions)

    def latents_to_videos_uint8(self, predicted: np.ndarray, *, obs_video: Any) -> np.ndarray:
        return np.zeros(
            (1, 1, self._num_predicted_frames, self._frame_size, self._frame_size, 3),
            dtype=np.uint8,
        )


def _make_validation_sample(
    num_predicted_frames: int, frame_size: int, *, num_history_frames: int = 1
) -> dict[str, Any]:
    """Build one `iter_validation_samples`-shaped sample marked as its trajectory's last."""
    return {
        "observation_video": np.zeros((1, 3, num_history_frames, frame_size, frame_size), dtype=np.float32),
        "prediction_video": np.zeros((1, 3, num_predicted_frames, frame_size, frame_size), dtype=np.float32),
        "text_embeddings": np.zeros((1, 8, 4), dtype=np.float32),
        "text_embeddings_mask": np.ones((1, 8), dtype=bool),
        "actions": np.zeros((1, num_predicted_frames, 7), dtype=np.float32),
        "repo_id": np.array(["stub/repo"]),
        "is_val_only": np.array([False]),
        "_validation_traj_idx": np.array([0]),
        "_validation_is_last_sample": np.array([True]),
    }


@pytest.mark.parametrize("configured_guidance_scale", [0.0, 5.0])
def test_joint_video_validation_samples_with_configured_guidance_scale(monkeypatch, configured_guidance_scale):
    """Video validation must sample with the model config's guidance scale.

    Guards against pinning the scale at the call site, which silently ignores
    `model.classifier_free_guidance_scale` and yields videos that do not match
    the guidance used at rollout time.
    """
    num_predicted_frames = 4
    frame_size = 16
    model = _StubVideoModel(
        classifier_free_guidance_scale=configured_guidance_scale,
        num_predicted_frames=num_predicted_frames,
        frame_size=frame_size,
    )

    logged_keys: list[str] = []
    monkeypatch.setattr(_validation.wandb, "Video", lambda *args, **kwargs: object())
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: logged_keys.extend(data))

    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))

    num_logged, _ = _validation.generate_joint_video_validation_logs(
        model=model,
        val_trajectories=[_make_validation_sample(num_predicted_frames, frame_size)],
        mesh=mesh,
        rng=jax.random.key(0),
        step=1000,
    )

    assert num_logged == 1
    assert len(logged_keys) == 1
    assert model.sampled_guidance_scales == [configured_guidance_scale]


def test_joint_video_validation_logs_each_dataset_under_its_own_section(monkeypatch):
    num_predicted_frames = 4
    frame_size = 16
    model = _StubVideoModel(
        classifier_free_guidance_scale=0.0, num_predicted_frames=num_predicted_frames, frame_size=frame_size
    )
    logged_keys: list[str] = []
    monkeypatch.setattr(_validation.wandb, "Video", lambda *args, **kwargs: object())
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: logged_keys.extend(data))
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))
    named_sample = {
        **_make_validation_sample(num_predicted_frames, frame_size),
        "sub_dataset_name": np.array(["robocoin"]),
    }

    _validation.generate_joint_video_validation_logs(
        model=model,
        val_trajectories=[named_sample],
        mesh=mesh,
        rng=jax.random.key(0),
        step=1000,
    )

    assert logged_keys == ["val_joint_robocoin/seen/stub/repo/episode_0_step_1000"]


def _run_validation(
    model: _StubVideoModel,
    monkeypatch: pytest.MonkeyPatch,
    num_predicted_frames: int,
    frame_size: int,
    **kwargs: Any,
) -> tuple[int, at.KeyArrayLike]:
    return _run_validation_on_sample(
        model, monkeypatch, _make_validation_sample(num_predicted_frames, frame_size), **kwargs
    )


def _run_validation_on_sample(
    model: _StubVideoModel, monkeypatch: pytest.MonkeyPatch, sample: dict[str, Any], **kwargs: Any
) -> tuple[int, at.KeyArrayLike]:
    monkeypatch.setattr(_validation.wandb, "Video", lambda *args, **kwargs: object())
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: None)
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))
    return _validation.generate_joint_video_validation_logs(
        model=model,
        val_trajectories=[sample],
        mesh=mesh,
        rng=jax.random.key(0),
        step=1000,
        **kwargs,
    )


def test_video_conditions_on_dataset_actions_by_default(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16, predict_actions=True)

    _run_validation(model, monkeypatch, 4, 16)

    assert model.sample_actions_calls == 0
    assert np.all(model.actions_seen_by_generate_latents[0] == 0.0)


def test_validation_preserves_missing_cameras_and_expert_context(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16, predict_actions=True)
    sample = _make_validation_sample(4, 16)
    sample.update(
        state=np.full((1, 7), 0.4, np.float32),
        state_history=np.arange(14, dtype=np.float32).reshape(1, 2, 7),
        state_history_is_pad=np.array([[False, True]]),
        action_history=np.arange(21, dtype=np.float32).reshape(1, 3, 7),
        action_history_is_pad=np.array([[True, False, False]]),
        arm_present=np.array([[True, False]]),
        camera_present=np.array([[True, False, True]]),
    )
    _run_validation_on_sample(model, monkeypatch, sample, actions_from_action_expert=True)

    (video,) = model.batches_seen_by_generate_latents
    (expert,) = model.expert_inputs
    np.testing.assert_array_equal(video["camera_present"][0], sample["camera_present"][0])
    for key in ("camera_present", "arm_present", "action_history", "action_history_is_pad"):
        np.testing.assert_array_equal(getattr(expert, key)[0], sample[key][0])
    for key in ("state_history", "state_history_is_pad"):
        np.testing.assert_array_equal(getattr(expert.observation, key)[0], sample[key][0])
    assert expert.action is None


def test_action_expert_chunk_replaces_the_dataset_actions(monkeypatch):
    """The sampled chunk must reach `generate_latents`, not merely be computed and dropped.

    The model conditions video generation on the action chunk, so substituting it is the entire
    point; computing it without passing it on would leave the videos unchanged.
    """
    model = _StubVideoModel(0.0, 4, 16, predict_actions=True)

    _run_validation(model, monkeypatch, 4, 16, actions_from_action_expert=True)

    assert model.sample_actions_calls == 1
    assert np.all(model.actions_seen_by_generate_latents[0] == _EXPERT_ACTION_VALUE)


@pytest.mark.parametrize("use_expert", [True, False])
def test_reject_action_substitution_that_would_leave_video_conditioning_unchanged(monkeypatch, use_expert):
    model = _StubVideoModel(0.0, 4, 16, predict_actions=True)
    sample = _make_validation_sample(4, 16)
    sample["video_conditioning_actions"] = np.zeros((1, 8, 7), dtype=np.float32)
    overrides = None if use_expert else (np.ones((1, 4, 7), dtype=np.float32),)

    with pytest.raises(ValueError, match="video_conditioning_actions"):
        _run_validation_on_sample(
            model, monkeypatch, sample, actions_from_action_expert=use_expert, action_overrides=overrides
        )

    assert model.sample_actions_calls == 0
    assert not model.actions_seen_by_generate_latents


def test_action_override_is_clipped_before_video_generation(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16, predict_actions=True)
    override = np.full((1, 4, 7), -6.0, dtype=np.float32)

    _run_validation(
        model,
        monkeypatch,
        4,
        16,
        action_overrides=(override,),
        action_clip_bounds=(-5.0, 5.0),
    )

    assert model.sample_actions_calls == 0
    assert np.all(model.actions_seen_by_generate_latents[0] == -5.0)


def test_dataset_text_mask_mode_requires_dataset_mask(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16, predict_actions=True)
    sample = _make_validation_sample(4, 16)
    del sample["text_embeddings_mask"]
    monkeypatch.setattr(_validation.wandb, "Video", lambda *args, **kwargs: object())
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: None)
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))

    with pytest.raises(KeyError, match="requires sample key 'text_embeddings_mask'"):
        _validation.generate_joint_video_validation_logs(
            model=model,
            val_trajectories=[sample],
            mesh=mesh,
            rng=jax.random.key(0),
            step=1000,
        )


def test_several_noise_samples_per_start_generate_from_distinct_noise(monkeypatch):
    """Each extra sample must be a fresh generation, not a re-render of the same one.

    The samples exist to show the spread the conditioning leaves open, so they are only
    informative if the sampler starts each one from different noise.
    """
    model = _StubVideoModel(0.0, 4, 16)

    num_logged, _ = _run_validation(model, monkeypatch, 4, 16, samples_per_start=5)

    assert num_logged == 1
    assert len(model.generation_keys) == 5
    assert len({key.tobytes() for key in model.generation_keys}) == 5


def test_single_noise_sample_keeps_its_generation_key(monkeypatch):
    """With one sample per start, each start's generation key must not depend on `samples_per_start`."""
    single_sample_model = _StubVideoModel(0.0, 4, 16)
    multi_sample_model = _StubVideoModel(0.0, 4, 16)

    _run_validation(single_sample_model, monkeypatch, 4, 16)
    _run_validation(multi_sample_model, monkeypatch, 4, 16, samples_per_start=3)

    np.testing.assert_array_equal(single_sample_model.generation_keys[0], multi_sample_model.generation_keys[0])


def _action_conditioning_config(sweep: tuple[float, ...] = (), seconds: float | None = None) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        video_validation_action_conditioning_seconds=seconds,
        video_validation_action_conditioning_seconds_sweep=sweep,
    )


def test_a_config_without_a_sweep_makes_one_pass_at_its_single_duration_under_the_given_prefix():
    config = _action_conditioning_config(seconds=1.0)

    passes = _validation.video_validation_action_conditioning_passes(config, key_prefix="val_joint")

    assert passes == (_validation.ActionConditioningPass(duration_seconds=1.0, key_prefix="val_joint"),)


def test_a_config_without_a_duration_or_sweep_generates_at_the_models_longest_duration():
    passes = _validation.video_validation_action_conditioning_passes(
        _action_conditioning_config(), key_prefix="val_joint"
    )

    assert passes == (_validation.ActionConditioningPass(duration_seconds=None, key_prefix="val_joint"),)


def test_a_sweep_makes_a_pass_per_duration_in_order_each_under_a_key_prefix_naming_it():
    config = _action_conditioning_config(sweep=(3.0, 0.0, 0.75))

    passes = _validation.video_validation_action_conditioning_passes(config, key_prefix="train_seen_joint")

    assert passes == (
        _validation.ActionConditioningPass(3.0, "train_seen_joint_actcond_3s"),
        _validation.ActionConditioningPass(0.0, "train_seen_joint_actcond_0s"),
        _validation.ActionConditioningPass(0.75, "train_seen_joint_actcond_0_75s"),
    )


def _run_validation_over_durations(
    model: _StubVideoModel,
    monkeypatch: pytest.MonkeyPatch,
    config: types.SimpleNamespace,
    *,
    rng: at.KeyArrayLike,
) -> tuple[int, at.KeyArrayLike, list[str]]:
    num_predicted_frames = 4
    frame_size = 16
    logged_keys: list[str] = []
    monkeypatch.setattr(_validation.wandb, "Video", lambda *args, **kwargs: object())
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: logged_keys.extend(data))
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))
    named_sample = {
        **_make_validation_sample(num_predicted_frames, frame_size),
        "sub_dataset_name": np.array(["robocoin"]),
    }
    num_logged, advanced_rng = _validation.generate_joint_video_validation_logs_over_durations(
        config,
        key_prefix="val_joint",
        model=model,
        val_trajectories=[named_sample],
        mesh=mesh,
        rng=rng,
        step=1000,
    )
    return num_logged, advanced_rng, logged_keys


def test_a_sweep_logs_every_duration_under_its_own_key_naming_the_duration_ahead_of_the_dataset(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16)
    config = _action_conditioning_config(sweep=(0.0, 1.0, 3.0))

    num_logged, _, logged_keys = _run_validation_over_durations(model, monkeypatch, config, rng=jax.random.key(0))

    assert num_logged == 3
    assert logged_keys == [
        "val_joint_actcond_0s_robocoin/seen/stub/repo/episode_0_step_1000",
        "val_joint_actcond_1s_robocoin/seen/stub/repo/episode_0_step_1000",
        "val_joint_actcond_3s_robocoin/seen/stub/repo/episode_0_step_1000",
    ]
    assert model.action_conditioning_durations == [0.0, 1.0, 3.0]


def test_a_sweep_starts_every_duration_from_the_same_noise_and_advances_the_key_like_one_pass(monkeypatch):
    sweep_model = _StubVideoModel(0.0, 4, 16)
    single_model = _StubVideoModel(0.0, 4, 16)
    rng = jax.random.key(7)

    _, sweep_rng, _ = _run_validation_over_durations(
        sweep_model, monkeypatch, _action_conditioning_config(sweep=(0.0, 1.0, 3.0)), rng=rng
    )
    _, single_rng, _ = _run_validation_over_durations(
        single_model, monkeypatch, _action_conditioning_config(seconds=1.0), rng=rng
    )

    assert len(sweep_model.generation_keys) == 3
    assert len({key.tobytes() for key in sweep_model.generation_keys}) == 1
    np.testing.assert_array_equal(sweep_model.generation_keys[1], single_model.generation_keys[0])
    np.testing.assert_array_equal(jax.random.key_data(sweep_rng), jax.random.key_data(single_rng))


def test_a_config_without_a_sweep_logs_under_the_unchanged_key_at_its_single_duration(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16)

    num_logged, _, logged_keys = _run_validation_over_durations(
        model, monkeypatch, _action_conditioning_config(seconds=1.0), rng=jax.random.key(0)
    )

    assert num_logged == 1
    assert logged_keys == ["val_joint_robocoin/seen/stub/repo/episode_0_step_1000"]
    assert model.action_conditioning_durations == [1.0]


def test_history_intro_plays_every_history_frame_then_holds_the_anchor():
    frame_size = 16
    history = np.stack([np.full((frame_size, frame_size, 3), 10 * (index + 1), dtype=np.uint8) for index in range(3)])

    intro = _validation.build_history_intro(history, min_frames=5)

    assert intro.shape == (5, frame_size, frame_size, 3)
    interior = (slice(None), slice(4, -4), slice(4, -4))
    np.testing.assert_array_equal(intro[:3][interior], history[interior])
    np.testing.assert_array_equal(intro[3:][interior], np.repeat(history[-1:], 2, axis=0)[interior])
    np.testing.assert_array_equal(intro[:, 0, 0], np.tile(np.array([0, 255, 0], dtype=np.uint8), (5, 1)))


def test_history_intro_longer_than_the_minimum_is_not_padded():
    history = np.zeros((9, 16, 16, 3), dtype=np.uint8)

    assert _validation.build_history_intro(history, min_frames=5).shape[0] == 9


def test_noise_sample_grid_sequences_ground_truth_and_every_sample():
    num_predicted_frames, frame_size, intro_frames = 4, 16, 2
    predictions = [
        np.full((num_predicted_frames, frame_size, frame_size, 3), index + 1, dtype=np.uint8) for index in range(5)
    ]

    grid = _validation.build_noise_samples_with_obs_intro(
        predictions,
        np.zeros((num_predicted_frames, frame_size, frame_size, 3), dtype=np.uint8),
        np.zeros((intro_frames, frame_size, frame_size, 3), dtype=np.uint8),
    )

    segment_frames = num_predicted_frames + intro_frames
    assert grid.shape == (segment_frames * 6, frame_size, frame_size, 3)
    for index, prediction in enumerate(predictions):
        segment_start = segment_frames * (index + 1) + intro_frames
        np.testing.assert_array_equal(grid[segment_start : segment_start + num_predicted_frames], prediction)


def test_noise_sample_grid_omits_unrecorded_ground_truth():
    num_predicted_frames, frame_size, intro_frames = 4, 16, 2
    prediction = np.ones((num_predicted_frames, frame_size, frame_size, 3), dtype=np.uint8)

    grid = _validation.build_noise_samples_with_obs_intro(
        [prediction],
        None,
        np.zeros((intro_frames, frame_size, frame_size, 3), dtype=np.uint8),
    )

    assert grid.shape == (intro_frames + num_predicted_frames, frame_size, frame_size, 3)
    np.testing.assert_array_equal(grid[intro_frames:], prediction)


def test_frame_labels_are_stamped_on_every_frame():
    video = np.zeros((3, 64, 200, 3), dtype=np.uint8)

    stamped = _logging_utils.stamp_frame_labels(video, ["history -1.50 s", "history -0.75 s", "history +0.00 s"])

    assert stamped.shape == video.shape
    assert stamped.dtype == np.uint8
    assert all((stamped[index, :30, :120] == 255).any() for index in range(3))
    np.testing.assert_array_equal(stamped[:, 40:], video[:, 40:])
    with pytest.raises(ValueError, match="labels"):
        _logging_utils.stamp_frame_labels(video, ["only one"])


def test_caption_band_wraps_long_captions_instead_of_truncating():
    video = np.zeros((2, 8, 300, 3), dtype=np.uint8)
    short = _logging_utils.append_caption_band(video, "pick up the cup")
    long = _logging_utils.append_caption_band(
        video, "pick up the red cup from the left side of the table and place it on the tray"
    )

    assert short.shape[2:] == video.shape[2:]
    assert short.shape[1] > video.shape[1]
    assert long.shape[1] > short.shape[1]
    assert (long[0, video.shape[1] :] == 255).any()
    np.testing.assert_array_equal(short[0], short[1])


def test_starts_with_captions_of_different_lengths_share_one_video(monkeypatch):
    """Prompts of one trajectory's starts can wrap to different line counts, giving grids of different heights."""
    num_predicted_frames, frame_size, fps = 4, 64, 4
    prompts = ("lift", "pick up the red cup from the left side of the table and place it on the tray")
    caption_heights = {
        _logging_utils.append_caption_band(np.zeros((1, 8, frame_size, 3), dtype=np.uint8), prompt).shape[1]
        for prompt in prompts
    }
    assert len(caption_heights) == len(prompts)
    model = _StubVideoModel(0.0, num_predicted_frames, frame_size)
    logged_video_arrays: list[np.ndarray] = []

    def capture_video(video_array: at.UInt8[np.ndarray, "frames 3 height width"], **kwargs):
        del kwargs
        logged_video_arrays.append(np.asarray(video_array))
        return object()

    monkeypatch.setattr(_validation.wandb, "Video", capture_video)
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: None)
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))
    samples = [
        {
            **_make_validation_sample(num_predicted_frames, frame_size),
            "prompt": np.array([prompt]),
            "_validation_is_last_sample": np.array([sample_index == len(prompts) - 1]),
        }
        for sample_index, prompt in enumerate(prompts)
    ]

    _validation.generate_joint_video_validation_logs(
        model=model,
        val_trajectories=samples,
        mesh=mesh,
        rng=jax.random.key(0),
        step=1000,
        fps=fps,
    )

    assert len(logged_video_arrays) == 1
    assert logged_video_arrays[0].shape[0] == len(prompts) * (fps + num_predicted_frames)


def test_observation_intro_lasts_one_second(monkeypatch):
    num_predicted_frames, frame_size, samples_per_start = 16, 16, 3
    fps = num_predicted_frames / 3
    model = _StubVideoModel(0.0, num_predicted_frames, frame_size)
    logged_video_arrays: list[np.ndarray] = []

    def capture_video(video_array: at.UInt8[np.ndarray, "frames 3 height width"], **kwargs):
        del kwargs
        logged_video_arrays.append(np.asarray(video_array))
        return object()

    monkeypatch.setattr(_validation.wandb, "Video", capture_video)
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: None)
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))

    _validation.generate_joint_video_validation_logs(
        model=model,
        val_trajectories=[_make_validation_sample(num_predicted_frames, frame_size)],
        mesh=mesh,
        rng=jax.random.key(0),
        step=1000,
        fps=fps,
        samples_per_start=samples_per_start,
        show_ground_truth=False,
    )

    assert len(logged_video_arrays) == 1
    assert logged_video_arrays[0].shape[0] == samples_per_start * (round(fps) + num_predicted_frames)


def test_history_model_intro_plays_the_whole_conditioning_history(monkeypatch):
    num_predicted_frames, frame_size, num_history_frames = 16, 16, 9
    fps = num_predicted_frames / 3
    model = _StubVideoModel(0.0, num_predicted_frames, frame_size)
    model.config = dataclasses.replace(
        model.config, obs_history_offsets=tuple(-1.5 + 0.1875 * index for index in range(num_history_frames))
    )
    logged_video_arrays: list[np.ndarray] = []

    def capture_video(video_array: at.UInt8[np.ndarray, "frames 3 height width"], **kwargs):
        del kwargs
        logged_video_arrays.append(np.asarray(video_array))
        return object()

    monkeypatch.setattr(_validation.wandb, "Video", capture_video)
    monkeypatch.setattr(_validation.wandb, "log", lambda data, **kwargs: None)
    devices = jax.devices()
    mesh = jax.sharding.Mesh(np.asarray(devices).reshape(len(devices), 1), ("data", "fsdp"))

    _validation.generate_joint_video_validation_logs(
        model=model,
        val_trajectories=[
            _make_validation_sample(num_predicted_frames, frame_size, num_history_frames=num_history_frames)
        ],
        mesh=mesh,
        rng=jax.random.key(0),
        step=1000,
        fps=fps,
        show_ground_truth=False,
    )

    assert logged_video_arrays[0].shape[0] == num_history_frames + num_predicted_frames


def test_ones_text_mask_mode_marks_all_positions_valid(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16)

    _run_validation(model, monkeypatch, 4, 16, text_mask_mode="ones")

    mask = model.batches_seen_by_generate_latents[0]["text_embeddings_mask"]
    np.testing.assert_array_equal(mask, np.ones((len(jax.devices()), 8), dtype=bool))


def _sample_with_per_latent_prompts() -> dict[str, Any]:
    sample = _make_validation_sample(4, 16)
    num_text_tokens = np.asarray(sample["text_embeddings"]).shape[-2]
    sample["latent_text_masks"] = np.zeros((1, 3, num_text_tokens), dtype=bool)
    sample["latent_text_masks"][0, 1, 2] = True
    sample["latent_text_slots"] = np.asarray([[0, 0, 1, 2]], dtype=np.int32)
    return sample


def test_per_latent_prompts_reach_video_generation(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16)
    sample = _sample_with_per_latent_prompts()

    _run_validation_on_sample(model, monkeypatch, sample)

    batch = model.batches_seen_by_generate_latents[0]
    np.testing.assert_array_equal(batch["latent_text_masks"][0], sample["latent_text_masks"][0])
    np.testing.assert_array_equal(batch["latent_text_slots"][0], sample["latent_text_slots"][0])


def test_per_latent_prompts_reject_the_all_ones_prompt_mask(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16)

    with pytest.raises(ValueError, match="require text_mask_mode='dataset'"):
        _run_validation_on_sample(model, monkeypatch, _sample_with_per_latent_prompts(), text_mask_mode="ones")


def test_default_validation_preserves_rng_stream(monkeypatch):
    model = _StubVideoModel(0.0, 4, 16)
    initial_rng = jax.random.key(0)
    expected_returned_rng, _ = jax.random.split(initial_rng)

    _, returned_rng = _run_validation(model, monkeypatch, 4, 16)

    np.testing.assert_array_equal(jax.random.key_data(returned_rng), jax.random.key_data(expected_returned_rng))


def _make_value_trajectory(length: int) -> dict[str, np.ndarray]:
    values = np.arange(length, dtype=np.float32)
    return {
        "state": values[:, None],
        "next_state": (values + 1.0)[:, None],
        "actions": np.zeros((length, 2, 3), dtype=np.float32),
        "next_actions": np.zeros((length, 2, 3), dtype=np.float32),
        "reward": np.zeros((length,), dtype=np.float32),
        "mc_return": values,
        "termination": np.zeros((length,), dtype=bool),
        "truncation": np.zeros((length,), dtype=bool),
    }


def test_predict_values_for_trajectory_uses_stable_shape_across_trajectories(monkeypatch):
    seen_batch_sizes: list[int] = []

    def compute_value(model, observation, action, rng=None, *, prediction_video=None, video_latents=None):
        del model, action
        seen_batch_sizes.append(int(observation.state.shape[0]))
        return observation.state[:, 0]

    monkeypatch.setattr(_validation, "_compute_value", compute_value)

    for trajectory_length in (5, 7):
        predicted_values = _validation.predict_values_for_trajectory(
            model=None,
            traj=_make_value_trajectory(trajectory_length),
            data_sharding=None,
            val_batch_size=4,
        )
        assert predicted_values == [float(index) for index in range(trajectory_length)]

    assert seen_batch_sizes == [4, 4, 4, 4]


# =============================================================================
# Value-validation conditioning-mode dispatch (mirrors JointVideoModel's
# expert_video_conditioning ladder without a maxdiffusion / VAE dependency).
# =============================================================================


class _LadderValueFunction(nnx.Module):
    """Stub value function exercising the same conditioning-mode branches as the real joint model's
    `compute_value`: "none" ignores video conditioning and "dataset_t0" requires a caller-supplied
    `future_video_latents`.

    `encode_prediction_video_latents` reduces `prediction_video` to a per-sample scalar (its mean)
    rather than doing a real VAE encode, so a test can tell whether the caller actually threaded the
    trajectory's own future frames through by varying `prediction_video` and observing the output move.
    `encode_calls` counts invocations, so a test can assert the encode is skipped entirely when a
    precomputed `video_latents` is available instead.
    """

    def __init__(self, expert_video_conditioning: str):
        self.config = types.SimpleNamespace(expert_video_conditioning=expert_video_conditioning)
        self.encode_calls = 0

    def encode_prediction_video_latents(self, observation_video, prediction_video):
        del observation_video
        self.encode_calls += 1
        return jnp.mean(prediction_video, axis=tuple(range(1, prediction_video.ndim)))

    def compute_value(self, observation, action=None, *, future_video_latents=None, rng=None):
        del action
        mode = self.config.expert_video_conditioning
        if mode == "none":
            # rng-sensitive (when given) rather than a constant function of `observation`, so a test
            # can tell an untouched rng from a re-split/folded-in one by comparing outputs bit-for-bit.
            if rng is not None:
                return jax.random.uniform(rng, observation.state.shape[:1])
            return observation.state[:, 0]
        if mode == "dataset_t0":
            if future_video_latents is None:
                raise ValueError("dataset_t0 requires future_video_latents")
            return future_video_latents
        raise ValueError(f"unhandled mode {mode!r}")


def _make_observation(b: int, *, observation_video: bool = False) -> _model.Observation:
    return _model.Observation(
        images={},
        image_masks={},
        state=jnp.arange(b, dtype=jnp.float32)[:, None],
        observation_video=(jnp.zeros((b, 3, 1, 4, 4), dtype=jnp.float32) if observation_video else None),
    )


def test_compute_value_none_mode_passes_rng_through_unmodified():
    """'none' must forward the exact `rng` it received to `model.compute_value` — no extra split or
    fold_in. The stub's 'none' branch is rng-sensitive (`jax.random.uniform(rng, ...)`), so any
    mutation of the key between the caller and `model.compute_value` would change the result: this
    would not pass merely by returning a value that happens to equal the direct call's.
    """
    model = _LadderValueFunction("none")
    obs = _make_observation(3)
    rng = jax.random.key(0)

    direct = model.compute_value(obs, None, rng=rng)
    via_helper = _validation._compute_value(model, obs, None, rng)

    np.testing.assert_array_equal(np.asarray(direct), np.asarray(via_helper))


def test_compute_value_dataset_t0_requires_observation_video():
    model = _LadderValueFunction("dataset_t0")
    obs = _make_observation(2, observation_video=False)
    prediction_video = jnp.zeros((2, 3, 3, 4, 4), dtype=jnp.float32)

    with pytest.raises(ValueError, match="observation_video=None"):
        _validation._compute_value(model, obs, None, None, prediction_video=prediction_video)


def test_compute_value_dataset_t0_prefers_precomputed_video_latents_and_skips_encode():
    """A latent-queue bundle's `video_latents` must reach `compute_value` directly — not through an
    encode of `prediction_video` — mirroring `_expert_conditioning_latents`'s identical
    precomputed-vs-encode branch at train time. Passes a `prediction_video` that would encode to a
    DIFFERENT value than `video_latents`, so a bug that encodes anyway and discards the result cannot
    pass by accident; `encode_calls` independently confirms the encode path never runs.
    """
    model = _LadderValueFunction("dataset_t0")
    obs = _make_observation(2, observation_video=True)
    prediction_video = jnp.ones((2, 3, 3, 4, 4), dtype=jnp.float32)  # would encode to 1.0
    video_latents = jnp.full((2,), 7.0, dtype=jnp.float32)

    result = _validation._compute_value(
        model, obs, None, None, prediction_video=prediction_video, video_latents=video_latents
    )

    np.testing.assert_allclose(np.asarray(result), np.full(2, 7.0, dtype=np.float32))
    assert model.encode_calls == 0


def _make_dataset_t0_trajectory(traj_len: int) -> dict[str, np.ndarray]:
    values = np.arange(traj_len, dtype=np.float32)
    return {
        "state": values[:, None],
        "next_state": (values + 1.0)[:, None],
        "actions": np.zeros((traj_len, 2, 3), dtype=np.float32),
        "next_actions": np.zeros((traj_len, 2, 3), dtype=np.float32),
        "reward": np.zeros((traj_len,), dtype=np.float32),
        "mc_return": values,
        "termination": np.zeros((traj_len,), dtype=bool),
        "truncation": np.zeros((traj_len,), dtype=bool),
        "observation_video": np.zeros((traj_len, 3, 1, 4, 4), dtype=np.float32),
        # Distinct per-timestep constant so a dropped/misrouted encode is visible in the output.
        "prediction_video": np.stack([np.full((3, 3, 4, 4), float(t)) for t in range(traj_len)]).astype(np.float32),
    }


def test_predict_values_for_trajectory_dataset_t0_crashes_without_prediction_video():
    """Regression repro for the launch blocker: a `dataset_t0` model against a trajectory missing
    `prediction_video` (e.g. an unconditioned data config paired with a conditioned model by mistake)
    must fail fast rather than silently producing garbage."""
    model = _LadderValueFunction("dataset_t0")
    traj = _make_dataset_t0_trajectory(5)
    del traj["prediction_video"]

    with pytest.raises(ValueError, match="prediction_video"):
        _validation.predict_values_for_trajectory(model, traj, data_sharding=None, val_batch_size=3)


def test_predict_values_for_trajectory_dataset_t0_runs_with_prediction_video():
    """`generate_validation_plots` -> `predict_values_for_trajectory` -> `_compute_value` must
    succeed end-to-end for a `dataset_t0` value config's validation trajectory, including the
    padded tail chunk."""
    model = _LadderValueFunction("dataset_t0")
    traj_len = 5
    traj = _make_dataset_t0_trajectory(traj_len)

    predicted_values = _validation.predict_values_for_trajectory(model, traj, data_sharding=None, val_batch_size=3)

    assert predicted_values == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_predict_values_for_trajectory_dataset_t0_runs_with_only_video_latents():
    """A trajectory that carries precomputed `video_latents` (a latent-queue bundle) and no
    `prediction_video` — `predict_values_for_trajectory` must succeed
    end-to-end on that trajectory shape too, through `Transition.from_batch`'s `video_latents`
    extraction rather than the `prediction_video` encode path."""
    model = _LadderValueFunction("dataset_t0")
    traj_len = 5
    traj = _make_dataset_t0_trajectory(traj_len)
    del traj["prediction_video"]
    traj["video_latents"] = np.arange(traj_len, dtype=np.float32) * 2.0

    predicted_values = _validation.predict_values_for_trajectory(model, traj, data_sharding=None, val_batch_size=3)

    assert predicted_values == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert model.encode_calls == 0


# -----------------------------------------------------------------------------
# generate_joint_video_validation_logs: per-sample key contract
# -----------------------------------------------------------------------------
#
# These exercise the per-sample key checks, which raise before any model call rather than
# silently skipping the sample: a video-validation model stub
# (`config.vae_temporal_downsample_factor` only — nothing else is ever read, since every case
# here must raise before `model.generate_latents` / `model.latents_to_videos_uint8` would be
# called) against a single-sample iterator missing the key the requested mode needs.


def _video_validation_model_stub() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        config=types.SimpleNamespace(
            vae_temporal_downsample_factor=4, obs_history_offsets=(0.0,), prediction_video_offsets=(0.25,)
        )
    )


def _single_device_mesh() -> jax.sharding.Mesh:
    devices = np.asarray(jax.devices()[:1])
    return jax.sharding.Mesh(devices, ("x",))


def test_generate_joint_video_validation_logs_raw_mode_requires_prediction_video():
    """A sample missing `prediction_video` must raise before any model call, naming `image_views` (the
    DataConfig knob that decides whether the ground-truth frames were decoded)."""
    sample = {"observation_video": np.zeros((1, 3, 1, 4, 4), dtype=np.float32)}

    with pytest.raises(KeyError, match="image_views"):
        _validation.generate_joint_video_validation_logs(
            _video_validation_model_stub(),
            [sample],
            mesh=_single_device_mesh(),
            rng=jax.random.key(0),
            step=0,
        )


def test_generate_joint_video_validation_logs_requires_observation_video():
    """A sample missing `observation_video` must raise: every video-validation sample must carry the
    frames the model conditions on."""
    with pytest.raises(KeyError, match="observation_video"):
        _validation.generate_joint_video_validation_logs(
            _video_validation_model_stub(),
            [{}],
            mesh=_single_device_mesh(),
            rng=jax.random.key(0),
            step=0,
        )
