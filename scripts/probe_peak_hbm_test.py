"""Tests for scripts/probe_peak_hbm.py."""

import dataclasses
import itertools
import json
import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import optimist.policies.yam_policy as _yam_policy
import optimist.training.sharding as sharding
import optimist.value_functions.base_value_functions as _value_fn
import optimist.video_prediction.backbones.ltx as _ltx_backbone
from optimist.video_prediction.joint import model_testing as _model_testing
import optimist.video_prediction.joint.config as _joint_config
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import yam_inputs as _yam_inputs
import optimist_core.prompt_style as _prompt_style
import optimist_core.text_embedding_lookup as _text_embedding_lookup
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as _unified_spaces

from . import probe_peak_hbm


def _tiny_model_config(tiny_metadata_path: str) -> _joint_config.JointVideoModelConfig:
    """A tiny LTX-backbone joint video config with a Monte-Carlo value objective.

    Mirrors the tiny cfg literal of `model_testing.TinyJointModelBuilder.build_model`; construction is a cheap
    frozen-dataclass build -- no backbone is instantiated until `create()`.
    """
    return _model_testing.joint_model_config(
        backbone=_ltx_backbone.LtxBackboneSpec(
            backbone_kwargs_path=tiny_metadata_path,
            vae_params_path=tiny_metadata_path,
            latent_channels=16,
            text_dim=64,
            text_seq_len=8,
            vae_temporal_downsample_factor=4,
            vae_spatial_downsample_factor=8,
        ),
        action_dim=7,
        pixel_height=32,
        pixel_width=64,
        obs_num_frames=1,
        pred_num_frames=4,
        proprio_dim=16,
        dtype="float32",
        prediction_video_offsets=(0.25, 0.5, 0.75, 1.0),
    )


def test_build_dummy_batch_shapes_keys_and_transition_roundtrip():
    """Faithful key set + shapes, and the batch builds a Transition (no maxdiffusion / GPU)."""
    model_config = _tiny_model_config(tiny_metadata_path="unused-no-backbone-built")
    batch_size = 2
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))

    batch = probe_peak_hbm.build_dummy_batch(model_config, batch_size, data_sharding)

    assert set(batch) == {
        "observation_video",
        "prediction_video",
        "text_embeddings",
        "text_embeddings_mask",
        "actions",
        "state",
        "next_state",
        "next_actions",
        "reward",
        "mc_return",
        "termination",
        "truncation",
        "image_is_pad",
        "action_is_pad",
        "fps",
    }
    assert batch["prediction_video"].shape == (batch_size, 3, 4, 32, 64)
    assert batch["state"].shape == (batch_size, 16)
    assert batch["image_is_pad"].dtype == jnp.bool_
    # Fails loudly if any hard-required key is missing.
    _value_fn.Transition.from_batch(batch)


def test_build_dummy_batch_gives_a_model_without_proprio_a_length_one_state_placeholder():
    model_config = dataclasses.replace(_tiny_model_config("unused"), proprio_dim=None)
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    batch = probe_peak_hbm.build_dummy_batch(model_config, 2, data_sharding)

    assert batch["state"].shape == (2, 1)


def _tiny_queue_fed_mc_model_config() -> _joint_config.JointVideoModelConfig:
    """The tiny MC config trained from a latent queue: bundles carry latents and the model holds no VAE."""
    return dataclasses.replace(_tiny_model_config("unused"), external_video_latents=True, include_vae=False)


def test_a_queue_fed_config_gets_the_bundles_latents_in_place_of_pixel_clips():
    model_config = _tiny_queue_fed_mc_model_config()
    batch_size = 2
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))

    batch = probe_peak_hbm.build_dummy_batch(model_config, batch_size, data_sharding)

    assert "observation_video" not in batch
    assert "prediction_video" not in batch
    for name, spec in model_config.external_video_latents_spec(batch_size=batch_size).items():
        assert batch[name].shape == spec.shape, name
        assert batch[name].dtype == spec.dtype, name
    transition = _value_fn.Transition.from_batch(batch)
    assert transition.observation_latents is not None
    assert transition.video_latents is not None
    assert transition.prediction_video is None


def test_the_value_loss_mask_is_in_the_batch_only_when_requested():
    model_config = _tiny_queue_fed_mc_model_config()
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))

    without_mask = probe_peak_hbm.build_dummy_batch(model_config, 2, data_sharding)
    with_mask = probe_peak_hbm.build_dummy_batch(model_config, 2, data_sharding, include_value_loss_mask=True)

    assert "value_loss_mask" not in without_mask
    assert with_mask["value_loss_mask"].shape == (2,)
    assert with_mask["value_loss_mask"].dtype == jnp.bool_
    assert bool(with_mask["value_loss_mask"].all())


def test_the_state_width_follows_the_models_gripper_conditioning():
    model_config = dataclasses.replace(
        _tiny_queue_fed_mc_model_config(),
        proprio_dim=None,
        video_gripper_conditioning=True,
        video_gripper_conditioning_mode="cross_attention",
    )
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))

    batch = probe_peak_hbm.build_dummy_batch(model_config, 2, data_sharding)

    assert batch["state"].shape == (2, _joint_config.UNIFIED_STATE_DIM)
    assert batch["next_state"].shape == (2, _joint_config.UNIFIED_STATE_DIM)


def _tiny_probe_config(monkeypatch, tmp_path):
    """Build a TrainConfig around the real tiny LTX backbone with a pytree-stable fake VAE.

    `init_train_state` builds the model twice -- once under `jax.eval_shape` to derive
    the sharding, once inside the init jit -- and requires identical pytree aux-data
    from both, so both builds get one shared fake VAE instance (production has one shared VAE too).
    """
    pytest.importorskip("maxdiffusion")
    import maxdiffusion.models.ltx2.autoencoder_kl_ltx2 as _vae_module

    import optimist.training.config as _config

    tiny_metadata_path = _model_testing.make_tiny_metadata(tmp_path, latent_channels=16)
    model_config = _tiny_model_config(tiny_metadata_path)
    _model_testing.install_fake_vae(monkeypatch, model_config)  # patch the VAE BEFORE create()
    shared_fake_vae = _vae_module.LTX2VideoAutoencoderKL(include_decoder=True)
    monkeypatch.setattr(_vae_module, "LTX2VideoAutoencoderKL", lambda *args, **kwargs: shared_fake_vae)
    return _config.TrainConfig(
        name="probe_peak_hbm_test",
        model=model_config,
        batch_size=2,
        num_train_steps=1,
        wandb_enabled=False,
    )


def test_probe_compile_only_on_the_tiny_backbone(monkeypatch, tmp_path):
    """Compile-only probe of the real tiny LTX backbone, on whatever backend the test runs on."""
    config = _tiny_probe_config(monkeypatch, tmp_path)
    # run=False: compile only (the OOM tripwire). memory_analysis is available on every backend,
    # and with no executed step there is no runtime peak to read, so no fail-fast fires.
    result = probe_peak_hbm.probe(config, run=False)
    assert result.runtime_peak_gib is None
    assert result.compile_temp_gib is not None
    assert result.compile_temp_gib >= 0.0


def test_a_pdd_student_under_distillation_is_refused_before_anything_is_built(monkeypatch, tmp_path):
    config = _tiny_probe_config(monkeypatch, tmp_path)
    monkeypatch.setattr(probe_peak_hbm._pdd, "distills", lambda pdd: True)

    with pytest.raises(ValueError, match=r"distills a PDD student.*frozen teacher"):
        probe_peak_hbm.probe(config, run=False)


def test_an_executed_step_without_runtime_memory_stats_fails_fast(monkeypatch):
    """A run whose backend reports no runtime peak (CPU) raises instead of returning an empty
    reading; `--no-run` is the explicit compile-only escape hatch."""
    compiled_train_step = types.SimpleNamespace(memory_analysis=lambda: None)
    device = types.SimpleNamespace(memory_stats=lambda: None, platform="cpu")
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: [device])

    with pytest.raises(RuntimeError, match="Runtime peak-HBM readout is unsupported"):
        probe_peak_hbm._read_peak_hbm(compiled_train_step, step_executed=True)


_GIB = 1024**3
_IDENTITY_STATE_ROW = np.zeros(16, dtype=np.float32)
_IDENTITY_STATE_ROW[[9, 13]] = 1.0


@dataclasses.dataclass(frozen=True)
class _UmiProbeModelConfig(_joint_config.JointVideoModelConfig):
    """A joint model config that skips the model's own validation, which UMI proprio ties to an LTX backbone.

    The dummy batch under test reads only the UMI settings and the state-history contract they define.
    """

    def __post_init__(self) -> None:
        """Skips the joint model's own validation."""


def _flow_expert_probe_model_config(*, umi: bool, lag_seconds=(0.1, 0.2)) -> _joint_config.JointVideoModelConfig:
    """The tiny queue-fed config with a flow expert that reads the unified state, with or without UMI proprio."""
    pytest.importorskip("maxdiffusion")
    from maxdiffusion.models.joint.mot_config import MoTExpertSpec
    from maxdiffusion.models.joint.mot_config import MoTNoisedActionTokenInputSpec
    from maxdiffusion.models.joint.mot_config import MoTSpec
    from maxdiffusion.models.joint.mot_config import MoTTimestepConditioningSpec
    from maxdiffusion.models.joint.mot_config import MoTVelocityHeadSpec

    flow = MoTExpertSpec(
        name="flow",
        hidden_dim=32,
        ffn_dim=64,
        token_inputs=(MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=MoTTimestepConditioningSpec(),
    )
    flow_expert_config = dataclasses.replace(
        _tiny_queue_fed_mc_model_config(),
        value_function_config=None,
        mot_config=MoTSpec(experts=(flow,)),
        predict_actions=True,
        proprio_dim=None,
        action_gripper_conditioning=True,
    )
    if not umi:
        return flow_expert_config
    return _UmiProbeModelConfig(
        **{
            **{field.name: getattr(flow_expert_config, field.name) for field in dataclasses.fields(flow_expert_config)},
            "expert_history": _joint_config.ExpertHistoryConfig(
                state=_joint_config.StateHistorySpec(
                    lag_seconds=lag_seconds,
                    scaling_path="umi_statistics.json",
                    encoder_hidden_dim=8,
                    variant="legacy_by_lag",
                )
            ),
        }
    )


def _single_device_data_sharding():
    mesh = sharding.make_mesh(1)
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))


def test_a_umi_dummy_batch_carries_identity_quaternions_and_a_state_history():
    lag_seconds = (0.1, 0.2, 0.3)
    model_config = _flow_expert_probe_model_config(umi=True, lag_seconds=lag_seconds)

    batch = probe_peak_hbm.build_dummy_batch(model_config, 2, _single_device_data_sharding())

    assert batch["state_history"].shape == (2, len(lag_seconds), 16)
    assert batch["state_history"].dtype == jnp.float32
    for key in ("state", "next_state"):
        np.testing.assert_array_equal(np.asarray(batch[key]), np.broadcast_to(_IDENTITY_STATE_ROW, (2, 16)))
    np.testing.assert_array_equal(
        np.asarray(batch["state_history"]), np.broadcast_to(_IDENTITY_STATE_ROW, (2, len(lag_seconds), 16))
    )
    transition = _value_fn.Transition.from_batch(batch)
    assert transition.observation.state_history.shape == (2, len(lag_seconds), 16)
    assert batch["state_history_is_pad"].shape == (2, len(lag_seconds))
    assert batch["state_history_is_pad"].dtype == jnp.bool_
    assert transition.observation.state_history_is_pad.shape == (2, len(lag_seconds))


def test_a_dummy_batch_carries_the_action_history_the_data_config_loads_and_its_pad_mask():
    model_config = _flow_expert_probe_model_config(umi=False)
    action_history_steps = 5

    batch = probe_peak_hbm.build_dummy_batch(
        model_config, 2, _single_device_data_sharding(), action_history_steps=action_history_steps
    )

    assert batch["action_history"].shape == (2, action_history_steps, model_config.action_dim)
    assert batch["action_history"].dtype == jnp.float32
    assert batch["action_history_is_pad"].shape == (2, action_history_steps)
    assert batch["action_history_is_pad"].dtype == jnp.bool_
    transition = _value_fn.Transition.from_batch(batch)
    assert transition.action_history.shape == (2, action_history_steps, model_config.action_dim)
    assert transition.action_history_is_pad.shape == (2, action_history_steps)


def test_a_dummy_batch_without_an_action_history_carries_none():
    batch = probe_peak_hbm.build_dummy_batch(
        _flow_expert_probe_model_config(umi=False), 2, _single_device_data_sharding()
    )

    assert "action_history" not in batch
    assert "action_history_is_pad" not in batch


def test_a_gripper_conditioned_dummy_batch_without_umi_has_identity_quaternions_but_no_history():
    model_config = _flow_expert_probe_model_config(umi=False)

    batch = probe_peak_hbm.build_dummy_batch(model_config, 2, _single_device_data_sharding())

    assert "state_history" not in batch
    np.testing.assert_array_equal(np.asarray(batch["state"]), np.broadcast_to(_IDENTITY_STATE_ROW, (2, 16)))


def test_a_dummy_batch_of_a_model_that_reads_a_plain_proprio_vector_stays_zero():
    batch = probe_peak_hbm.build_dummy_batch(_tiny_model_config("unused"), 2, _single_device_data_sharding())

    assert "state_history" not in batch
    assert not np.any(np.asarray(batch["state"]))
    assert not np.any(np.asarray(batch["next_state"]))


def _fake_device(device_id: int, peak_gib: float, limit_gib: float = 16.0, in_use_gib: float | None = None):
    stats = {"peak_bytes_in_use": int(peak_gib * _GIB), "bytes_limit": int(limit_gib * _GIB)}
    if in_use_gib is not None:
        stats["bytes_in_use"] = int(in_use_gib * _GIB)
    return types.SimpleNamespace(id=device_id, platform="tpu", memory_stats=lambda: stats)


_NO_COMPILE_ANALYSIS = types.SimpleNamespace(memory_analysis=lambda: None)


def test_every_local_device_is_read_and_the_fullest_one_headlines(monkeypatch):
    devices = [_fake_device(0, 10.0), _fake_device(1, 14.0), _fake_device(2, 12.0, limit_gib=15.0)]
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: devices)

    result = probe_peak_hbm._read_peak_hbm(_NO_COMPILE_ANALYSIS, step_executed=True)

    assert [(report.process_index, report.device_id) for report in result.device_reports] == [(0, 0), (0, 1), (0, 2)]
    assert result.runtime_peak_gib == 14.0
    assert result.runtime_limit_gib == 16.0
    assert result.device_reports[2].peak_fraction == 12.0 / 15.0
    assert result.device_reports[2].limit_bytes == 15 * _GIB


def test_a_device_without_a_memory_limit_fails_fast(monkeypatch):
    broken = types.SimpleNamespace(id=1, platform="tpu", memory_stats=lambda: {"peak_bytes_in_use": _GIB})
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: [_fake_device(0, 1.0), broken])

    with pytest.raises(RuntimeError, match="bytes_limit"):
        probe_peak_hbm._read_peak_hbm(_NO_COMPILE_ANALYSIS, step_executed=True)


def _pretend_to_be_two_processes(monkeypatch, other_process: dict[str, int]) -> None:
    """Make the coordination-service gather return this process's value and another process's, by stage."""
    monkeypatch.setattr(probe_peak_hbm.jax, "process_count", lambda: 2)
    monkeypatch.setattr(
        probe_peak_hbm._host_coordination, "allgather_int", lambda value, *, stage: (value, other_process[stage])
    )


def test_device_reports_of_every_process_reach_every_process(monkeypatch):
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: [_fake_device(0, 10.0), _fake_device(1, 12.0)])
    _pretend_to_be_two_processes(
        monkeypatch,
        {
            "probe local device count": 2,
            "probe device_id 0": 4,
            "probe device_id 1": 5,
            "probe peak_bytes 0": 15 * _GIB,
            "probe peak_bytes 1": 9 * _GIB,
            "probe limit_bytes 0": 16 * _GIB,
            "probe limit_bytes 1": 16 * _GIB,
        },
    )

    result = probe_peak_hbm._read_peak_hbm(_NO_COMPILE_ANALYSIS, step_executed=True)

    assert [(report.process_index, report.device_id) for report in result.device_reports] == [
        (0, 0),
        (0, 1),
        (1, 4),
        (1, 5),
    ]
    assert result.runtime_peak_gib == 15.0
    assert [report.peak_bytes for report in result.device_reports] == [10 * _GIB, 12 * _GIB, 15 * _GIB, 9 * _GIB]


def test_processes_that_disagree_on_their_device_count_fail_fast(monkeypatch):
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: [_fake_device(0, 10.0)])
    _pretend_to_be_two_processes(monkeypatch, {"probe local device count": 4})

    with pytest.raises(RuntimeError, match="different numbers of local devices"):
        probe_peak_hbm._read_peak_hbm(_NO_COMPILE_ANALYSIS, step_executed=True)


def test_a_compile_only_probe_reads_no_devices(monkeypatch):
    def unexpected_devices():
        raise AssertionError("a compile-only probe must not read runtime memory")

    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", unexpected_devices)

    result = probe_peak_hbm._read_peak_hbm(_NO_COMPILE_ANALYSIS, step_executed=False)

    assert result.device_reports == ()
    assert result.runtime_peak_gib is None


def test_negative_timed_steps_fail_fast_before_anything_is_built():
    with pytest.raises(ValueError, match="timed_steps must be non-negative"):
        probe_peak_hbm.probe(None, timed_steps=-1)


def _fake_timing(monkeypatch, clock_readings: list[float], *, on_barrier) -> None:
    """Replace the probe's clock and barrier with scripted ones, without touching the global modules."""
    clock = iter(clock_readings)
    monkeypatch.setattr(probe_peak_hbm, "time", types.SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(probe_peak_hbm, "multihost_utils", types.SimpleNamespace(sync_global_devices=on_barrier))


def test_timed_steps_each_start_behind_a_barrier_and_feed_back_the_returned_state(monkeypatch):
    events = []
    _fake_timing(monkeypatch, [0.0, 0.5, 10.0, 10.5, 20.0, 20.5], on_barrier=lambda name: events.append(("sync", name)))

    def run_step(state):
        events.append(("step", state))
        return state + 1

    seconds_per_step = probe_peak_hbm._time_steps(run_step, 0, timed_steps=3)

    assert seconds_per_step == 0.5
    assert [event for event in events if event[0] == "step"] == [("step", 0), ("step", 1), ("step", 2)]
    assert [event[0] for event in events] == ["sync", "step"] * 3


def test_the_step_time_is_the_slowest_processs_mean(monkeypatch):
    _fake_timing(monkeypatch, [0.0, 0.5, 1.0, 1.5], on_barrier=lambda name: None)
    _pretend_to_be_two_processes(monkeypatch, {"probe seconds per step": 2_000_000})

    seconds_per_step = probe_peak_hbm._time_steps(lambda state: state, 0, timed_steps=2)

    assert seconds_per_step == 2.0


# =============================================================================
# Serving probe: the gate, the report and the worst-case request
# =============================================================================

_HEADROOM_BYTES = 2 * _GIB


def _serving_phase(
    name: str, *devices: tuple[int, int, int], elapsed_seconds: float = 1.0
) -> probe_peak_hbm.ServingPhase:
    """A phase whose devices are given as (in_use_bytes, peak_bytes, limit_bytes)."""
    return probe_peak_hbm.ServingPhase(
        name=name,
        elapsed_seconds=elapsed_seconds,
        device_reports=tuple(
            probe_peak_hbm.DeviceMemoryReport(
                process_index=0, device_id=index, peak_bytes=peak, limit_bytes=limit, in_use_bytes=in_use
            )
            for index, (in_use, peak, limit) in enumerate(devices)
        ),
    )


def test_a_serving_phase_reads_the_live_bytes_beside_the_cumulative_peak_of_every_device(monkeypatch):
    devices = [_fake_device(0, 10.0, in_use_gib=6.0), _fake_device(1, 12.0, limit_gib=15.0, in_use_gib=7.0)]
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: devices)
    monkeypatch.setattr(probe_peak_hbm.jax, "process_index", lambda: 0)
    recorder = probe_peak_hbm.ServingPhaseRecorder()

    recorder.record("model loaded")
    recorder.record("request served")

    first_phase, second_phase = recorder.phases
    assert [phase.name for phase in recorder.phases] == ["model loaded", "request served"]
    assert [
        (report.device_id, report.in_use_bytes, report.peak_bytes, report.limit_bytes)
        for report in first_phase.device_reports
    ] == [(0, 6 * _GIB, 10 * _GIB, 16 * _GIB), (1, 7 * _GIB, 12 * _GIB, 15 * _GIB)]
    assert second_phase.elapsed_seconds >= first_phase.elapsed_seconds >= 0.0


def test_a_serving_phase_fails_fast_on_a_device_that_reports_no_live_bytes(monkeypatch):
    monkeypatch.setattr(probe_peak_hbm.jax, "local_devices", lambda: [_fake_device(0, 1.0)])
    monkeypatch.setattr(probe_peak_hbm.jax, "process_index", lambda: 0)

    with pytest.raises(RuntimeError, match="bytes_in_use"):
        probe_peak_hbm.ServingPhaseRecorder().record("model loaded")


@pytest.mark.parametrize(("peak_bytes", "fits"), [(14 * _GIB - 1, True), (14 * _GIB, True), (14 * _GIB + 1, False)])
def test_the_serving_gate_passes_up_to_exactly_the_reserve_and_fails_one_byte_past_it(peak_bytes, fits):
    result = probe_peak_hbm.ServingProbeResult(
        phases=(_serving_phase("request", (8 * _GIB, peak_bytes, 16 * _GIB)),), headroom_bytes=_HEADROOM_BYTES
    )

    assert result.fits is fits
    assert bool(result.over_budget) is not fits


def test_the_serving_gate_holds_each_device_to_its_own_limit_and_names_the_failing_ones():
    result = probe_peak_hbm.ServingProbeResult(
        phases=(
            _serving_phase(
                "request",
                (8 * _GIB, 13 * _GIB, 16 * _GIB),
                (8 * _GIB, 13 * _GIB, 14 * _GIB),
                (8 * _GIB, 12 * _GIB, 14 * _GIB),
            ),
        ),
        headroom_bytes=_HEADROOM_BYTES,
    )

    assert [report.device_id for report in result.over_budget] == [1]
    assert not result.fits
    verdict = probe_peak_hbm.format_serving_report(result)[-1]
    assert verdict.startswith("DOES NOT FIT:")
    assert "device 1 by 1.00 GiB" in verdict
    assert "device 0" not in verdict
    assert "device 2" not in verdict


def test_the_serving_gate_reads_the_peaks_of_the_last_phase():
    result = probe_peak_hbm.ServingProbeResult(
        phases=(
            _serving_phase("model loaded", (6 * _GIB, 7 * _GIB, 16 * _GIB)),
            _serving_phase("request served", (7 * _GIB, 15 * _GIB, 16 * _GIB)),
        ),
        headroom_bytes=_HEADROOM_BYTES,
    )

    assert [report.peak_bytes for report in result.final_reports] == [15 * _GIB]
    assert not result.fits


def test_the_serving_report_lists_each_phase_every_device_and_the_verdict():
    result = probe_peak_hbm.ServingProbeResult(
        phases=(
            _serving_phase(
                "model loaded", (6 * _GIB, 7 * _GIB, 16 * _GIB), (6 * _GIB, 7 * _GIB, 16 * _GIB), elapsed_seconds=90.0
            ),
            _serving_phase(
                "worst-case request served",
                (7 * _GIB, 12 * _GIB, 16 * _GIB),
                (7 * _GIB, 13 * _GIB, 16 * _GIB),
                elapsed_seconds=140.0,
            ),
        ),
        headroom_bytes=_HEADROOM_BYTES,
    )

    lines = probe_peak_hbm.format_serving_report(result)

    assert any(line.startswith("model loaded") and "90.0" in line for line in lines)
    assert any(line.startswith("worst-case request served") and "13.00" in line for line in lines)
    assert any(line.startswith("device 0: peak 12.00 GiB of 16.00 GiB") for line in lines)
    assert any(line.startswith("device 1: peak 13.00 GiB of 16.00 GiB") for line in lines)
    assert lines[-1].startswith("FIT:")
    assert "device 1" in lines[-1]
    assert "+1.00 GiB" in lines[-1]
    headline = result.peak_hbm()
    assert (headline.runtime_peak_gib, headline.runtime_limit_gib) == (13.0, 16.0)
    assert headline.device_reports == result.final_reports
    assert headline.compile_temp_gib is None


def test_a_serving_result_and_phase_refuse_what_cannot_be_reported():
    with pytest.raises(ValueError, match="at least one phase"):
        probe_peak_hbm.ServingProbeResult(phases=(), headroom_bytes=0)
    report_without_live_bytes = probe_peak_hbm.DeviceMemoryReport(0, 0, _GIB, 2 * _GIB)
    with pytest.raises(ValueError, match="in_use_bytes"):
        probe_peak_hbm.ServingPhase(
            name="model loaded", elapsed_seconds=0.0, device_reports=(report_without_live_bytes,)
        )


class _EventLog:
    """A stand-in recorder that logs the phases it is asked to read among the events of the code it brackets."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def record(self, name: str) -> None:
        self.events.append(f"record: {name}")


def test_the_prompt_encoder_build_is_bracketed_by_memory_readings_and_the_original_is_restored():
    log = _EventLog()

    def original_build(*args, **kwargs):
        log.events.append(f"build {args} {kwargs}")
        return "encoder step"

    policy_config = types.SimpleNamespace(prompt_token_encoder_for_serving=original_build)

    with probe_peak_hbm._recording_prompt_encoder_build(policy_config, log):
        built = policy_config.prompt_token_encoder_for_serving("twin", devices=[0, 1])

    assert built == "encoder step"
    assert log.events == [
        "record: model loaded, before the prompt encoder",
        "build ('twin',) {'devices': [0, 1]}",
        "record: prompt encoder built and warmed up",
    ]
    assert policy_config.prompt_token_encoder_for_serving is original_build


def test_a_policy_build_that_never_builds_the_prompt_encoder_fails_the_probe():
    def original_build(*args, **kwargs):
        raise AssertionError("not called")

    policy_config = types.SimpleNamespace(prompt_token_encoder_for_serving=original_build)

    with (
        pytest.raises(RuntimeError, match="built 0 prompt encoders"),
        probe_peak_hbm._recording_prompt_encoder_build(policy_config, _EventLog()),
    ):
        pass

    assert policy_config.prompt_token_encoder_for_serving is original_build


def test_a_config_with_no_prompt_encoder_to_build_fails_the_probe_before_the_encoder_phase_is_logged():
    log = _EventLog()
    policy_config = types.SimpleNamespace(prompt_token_encoder_for_serving=lambda *args, **kwargs: None)
    original_build = policy_config.prompt_token_encoder_for_serving

    with (
        pytest.raises(RuntimeError, match="built no prompt encoder"),
        probe_peak_hbm._recording_prompt_encoder_build(policy_config, log),
    ):
        policy_config.prompt_token_encoder_for_serving("twin")

    assert log.events == ["record: model loaded, before the prompt encoder"]
    assert policy_config.prompt_token_encoder_for_serving is original_build


def test_the_original_prompt_encoder_build_is_restored_when_the_policy_build_fails():
    def original_build(*args, **kwargs):
        raise AssertionError("not called")

    policy_config = types.SimpleNamespace(prompt_token_encoder_for_serving=original_build)

    with pytest.raises(MemoryError), probe_peak_hbm._recording_prompt_encoder_build(policy_config, _EventLog()):
        raise MemoryError

    assert policy_config.prompt_token_encoder_for_serving is original_build


# -----------------------------------------------------------------------------
# What the reply's echo has to show
# -----------------------------------------------------------------------------


def _filled_echo() -> dict:
    return {
        "slot_prompts": ["episode", "a", "b", "c", "d"],
        "latent_prompts": ["episode", "episode", "a", "b", "c", "d"],
        "latent_slots": [0, 0, 1, 2, 3, 4],
        "overflow_latents": [],
    }


def test_an_echo_with_every_slot_filled_and_read_passes():
    probe_peak_hbm.check_prompt_echo(_filled_echo(), num_slots=5)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"slot_prompts": ["episode", "a", "b", "c", ""]}, "must hold a prompt"),
        ({"slot_prompts": ["episode", "a", "b", "c"]}, "must hold a prompt"),
        ({"overflow_latents": [5]}, "found no slot"),
        ({"latent_slots": [0, 0, 1, 2, 3, 3]}, "read by a latent"),
    ],
)
def test_an_echo_that_shows_an_unfilled_unread_or_overflowing_slot_fails(change, message):
    with pytest.raises(ValueError, match=message):
        probe_peak_hbm.check_prompt_echo({**_filled_echo(), **change}, num_slots=5)


def test_a_reply_without_an_echo_means_the_server_did_not_build_the_prompts():
    with pytest.raises(ValueError, match="no latent_prompt_echo"):
        probe_peak_hbm.check_prompt_echo(None, num_slots=5)


# -----------------------------------------------------------------------------
# The command line
# -----------------------------------------------------------------------------

_TRAINING_DEFAULTS = {
    "tpu_run": False,
    "batch_size": None,
    "gradient_accumulation_steps": None,
    "attention": None,
    "frames": None,
    "run": True,
    "timed_steps": 3,
    "seed": None,
}


def _check_flags(*, serve: bool, training: dict | None = None, **serving: object) -> None:
    serving_flags = {"checkpoint_dir": None, "num_candidates": None, "tensor_devices": None, "headroom_gib": None}
    probe_peak_hbm.check_mode_flags(
        serve=serve,
        training_flags={**_TRAINING_DEFAULTS, **(training or {})},
        serving_flags={**serving_flags, **serving},
    )


def test_a_serving_run_with_its_three_choices_made_passes():
    _check_flags(serve=True, checkpoint_dir="/dev/shm/step", num_candidates=2, tensor_devices=2)
    _check_flags(serve=True, checkpoint_dir="/dev/shm/step", num_candidates=2, tensor_devices=2, headroom_gib=0.0)


def test_a_serving_run_has_no_default_for_the_checkpoint_the_candidates_or_the_tensor_width():
    with pytest.raises(ValueError, match="--serve needs --checkpoint-dir, --num-candidates, --tensor-devices"):
        _check_flags(serve=True)
    with pytest.raises(ValueError, match="--serve needs --num-candidates"):
        _check_flags(serve=True, checkpoint_dir="/dev/shm/step", tensor_devices=2)


@pytest.mark.parametrize(
    ("training", "flags"),
    [
        ({"batch_size": 8}, "--batch-size"),
        ({"run": False}, "--no-run"),
        ({"tpu_run": True, "timed_steps": 0}, "--tpu-run, --timed-steps"),
        ({"attention": "splash"}, "--attention"),
    ],
)
def test_a_serving_run_rejects_the_training_probes_flags(training, flags):
    with pytest.raises(ValueError, match=f"{flags} configure the training-step probe"):
        _check_flags(serve=True, training=training, checkpoint_dir="/dev/shm/step", num_candidates=2, tensor_devices=2)


def test_the_serving_flags_need_serve():
    with pytest.raises(ValueError, match="--checkpoint-dir, --num-candidates apply only with --serve"):
        _check_flags(serve=False, checkpoint_dir="/dev/shm/step", num_candidates=2)
    _check_flags(serve=False)


@pytest.mark.parametrize(
    ("serving", "message"),
    [
        ({"num_candidates": 0}, "--num-candidates must be at least 1"),
        ({"tensor_devices": 0}, "--tensor-devices must be at least 1"),
        ({"headroom_gib": -0.5}, "--headroom-gib must not be negative"),
    ],
)
def test_a_serving_run_rejects_values_that_cannot_describe_a_server(serving, message):
    flags = {"checkpoint_dir": "/dev/shm/step", "num_candidates": 2, "tensor_devices": 2, **serving}

    with pytest.raises(ValueError, match=message):
        _check_flags(serve=True, **flags)


# -----------------------------------------------------------------------------
# The worst-case prompt schedule, through the server's own prompt chain
# -----------------------------------------------------------------------------


class _CharacterTokenizer:
    """Stands in for the Gemma tokenizer at three characters a token, which over-counts Gemma's roughly four."""

    max_tokens = 128
    pad_token_id = 0

    def token_ids(self, prompt: str) -> list[int]:
        return [2] * (1 + math.ceil(len(prompt.strip()) / 3))


def _latent_offsets(
    num_observation_latents: int, num_prediction_latents: int, offsets_per_latent: int, window_seconds: float = 3.0
) -> tuple[tuple[float, ...], ...]:
    """Per latent, the frame offsets (seconds) it reads: the observation latents read the current frame, and the
    prediction latents each read the next `offsets_per_latent` of an even grid over `window_seconds`."""
    num_offsets = num_prediction_latents * offsets_per_latent
    grid = [round(window_seconds * (index + 1) / num_offsets, 4) for index in range(num_offsets)]
    prediction_offsets = tuple(
        tuple(grid[latent * offsets_per_latent : (latent + 1) * offsets_per_latent])
        for latent in range(num_prediction_latents)
    )
    return ((0.0,),) * num_observation_latents + prediction_offsets


def _server_prompt_chain(offsets, *, fps: float, num_slots: int, num_observation_latents: int, skip_prompts=()) -> list:
    """The transforms a prompt-building serve twin runs on a request's prompt and schedule, as
    `data_configs.shared.online_prompt_transforms` builds them, with a character tokenizer for Gemma's."""
    return [
        _text_embedding_lookup.ScheduledLatentPrompts(
            latent_prompt_frame_offsets=offsets, fps=fps, skip_prompts=tuple(skip_prompts)
        ),
        _ltx_prompt_tokens.TokenizeLatentPrompts(_CharacterTokenizer(), num_slots),
        _transforms.ValidateLatentTextInputs(
            num_slots=num_slots,
            num_latents=len(offsets),
            num_history_latents=num_observation_latents,
            history_prompts=False,
            history_reads_one_slot=True,
            text_key="text_token_ids",
        ),
        _ltx_prompt_tokens.EchoLatentPromptSlots(),
    ]


def _run_chain(chain: list, data: dict) -> dict:
    for transform in chain:
        data = transform(data)
    return data


def _echo_of(data: dict) -> dict:
    return json.loads(data[_text_embedding_lookup.LATENT_PROMPT_ECHO_KEY])


_EPISODE_PROMPT = probe_peak_hbm._WORST_CASE_EPISODE_PROMPT
_STEP_PROMPTS = probe_peak_hbm._WORST_CASE_STEP_PROMPTS[:4]


def _worst_case_schedule(offsets, *, num_observation_latents: int, fps: float, step_prompts=_STEP_PROMPTS, skip=()):
    return probe_peak_hbm.build_worst_case_prompt_schedule(
        offsets,
        num_observation_latents=num_observation_latents,
        fps=fps,
        episode_prompt=_EPISODE_PROMPT,
        step_prompts=step_prompts,
        skip_prompts=skip,
    )


@pytest.mark.parametrize(
    ("num_observation_latents", "num_prediction_latents", "offsets_per_latent", "fps"),
    [(3, 7, 3, 30.0), (2, 8, 2, 24.0), (1, 4, 1, 30.0), (3, 5, 4, 30.0)],
)
def test_the_worst_case_schedule_fills_five_slots_each_read_by_a_latent_in_the_servers_prompt_chain(
    num_observation_latents, num_prediction_latents, offsets_per_latent, fps
):
    offsets = _latent_offsets(num_observation_latents, num_prediction_latents, offsets_per_latent)
    schedule = _worst_case_schedule(offsets, num_observation_latents=num_observation_latents, fps=fps)
    chain = _server_prompt_chain(offsets, fps=fps, num_slots=5, num_observation_latents=num_observation_latents)

    echo = _echo_of(_run_chain(chain, {"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule}))

    assert len(set(echo["latent_prompts"])) == 5
    assert set(echo["latent_slots"]) == {0, 1, 2, 3, 4}
    assert echo["slot_prompts"] == [_EPISODE_PROMPT, *_STEP_PROMPTS]
    assert echo["latent_prompts"][:num_observation_latents] == [_EPISODE_PROMPT] * num_observation_latents
    assert echo["overflow_latents"] == []
    assert echo["schedule_ends_early"] is False
    probe_peak_hbm.check_prompt_echo(echo, num_slots=5)


def test_the_worst_case_schedule_splits_the_prediction_latents_into_consecutive_groups_of_one_step_each():
    offsets = _latent_offsets(3, 7, 3)
    schedule = _worst_case_schedule(offsets, num_observation_latents=3, fps=30.0)
    chain = _server_prompt_chain(offsets, fps=30.0, num_slots=5, num_observation_latents=3)

    echo = _echo_of(_run_chain(chain, {"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule}))

    prediction_prompts = echo["latent_prompts"][3:]
    assert [prompt for prompt in _STEP_PROMPTS for _ in range(prediction_prompts.count(prompt))] == prediction_prompts
    assert [window["prompt"] for window in schedule] == list(_STEP_PROMPTS)
    assert all(earlier["end_s"] == later["start_s"] for earlier, later in itertools.pairwise(schedule))


def test_the_worst_case_schedule_ends_past_the_last_frame_any_latent_reads_and_starts_after_the_current_frame():
    offsets = _latent_offsets(3, 7, 3)
    schedule = _worst_case_schedule(offsets, num_observation_latents=3, fps=30.0)

    assert schedule[-1]["end_s"] >= _text_embedding_lookup.schedule_end_covering_all_frames_s(offsets, 30.0)
    assert schedule[0]["start_s"] > 0.0


def test_the_probes_own_step_prompts_fill_a_six_slot_prompt_chain():
    offsets = _latent_offsets(3, 7, 3)
    step_prompts = probe_peak_hbm._WORST_CASE_STEP_PROMPTS
    schedule = _worst_case_schedule(offsets, num_observation_latents=3, fps=30.0, step_prompts=step_prompts)
    chain = _server_prompt_chain(offsets, fps=30.0, num_slots=6, num_observation_latents=3)

    echo = _echo_of(_run_chain(chain, {"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule}))

    assert set(echo["latent_slots"]) == {0, 1, 2, 3, 4, 5}
    probe_peak_hbm.check_prompt_echo(echo, num_slots=6)


def test_a_model_with_fewer_slots_gets_the_leading_steps():
    offsets = _latent_offsets(3, 7, 3)
    schedule = _worst_case_schedule(offsets, num_observation_latents=3, fps=30.0, step_prompts=_STEP_PROMPTS[:2])
    chain = _server_prompt_chain(offsets, fps=30.0, num_slots=3, num_observation_latents=3)

    echo = _echo_of(_run_chain(chain, {"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule}))

    assert echo["slot_prompts"] == [_EPISODE_PROMPT, *_STEP_PROMPTS[:2]]
    probe_peak_hbm.check_prompt_echo(echo, num_slots=3)


def test_the_worst_case_schedule_needs_a_prediction_latent_for_every_step():
    offsets = _latent_offsets(3, 3, 3)

    with pytest.raises(ValueError, match="4 steps need 4 prediction latents"):
        _worst_case_schedule(offsets, num_observation_latents=3, fps=30.0)


def test_the_worst_case_schedule_refuses_a_step_the_server_skips():
    offsets = _latent_offsets(3, 7, 3)

    with pytest.raises(ValueError, match="server skips"):
        _worst_case_schedule(offsets, num_observation_latents=3, fps=30.0, skip=(_STEP_PROMPTS[1],))


def test_the_worst_case_schedule_refuses_a_step_that_is_the_first_after_normalization():
    first_step, _, third_step, fourth_step = _STEP_PROMPTS
    first_step_in_capitals = first_step.upper() + "."

    with pytest.raises(ValueError, match="differ after prompt normalization"):
        _worst_case_schedule(
            _latent_offsets(3, 7, 3),
            num_observation_latents=3,
            fps=30.0,
            step_prompts=(first_step, first_step_in_capitals, third_step, fourth_step),
        )


def test_the_worst_case_schedule_refuses_a_step_that_is_the_episode_prompt_after_normalization():
    with pytest.raises(ValueError, match="differ after prompt normalization"):
        _worst_case_schedule(
            _latent_offsets(3, 7, 3),
            num_observation_latents=3,
            fps=30.0,
            step_prompts=(_EPISODE_PROMPT.lower(), *_STEP_PROMPTS[1:]),
        )


def test_the_worst_case_schedule_needs_a_step():
    with pytest.raises(ValueError, match="at least one step prompt"):
        _worst_case_schedule(_latent_offsets(3, 7, 3), num_observation_latents=3, fps=30.0, step_prompts=())


def test_the_worst_case_prompts_follow_the_house_style_the_video_model_trained_on():
    assert _prompt_style.lint_episode_prompt(_EPISODE_PROMPT) == []
    vocabulary = _prompt_style.load_step_vocabulary()
    for step in _STEP_PROMPTS:
        assert _prompt_style.lint_latent_step(step, skip_prompts=(), vocabulary=vocabulary) == [], step


# -----------------------------------------------------------------------------
# The worst-case observation
# -----------------------------------------------------------------------------


def _serving_model_config(*, umi_lag_seconds: tuple[float, ...] | None = None, num_slots: int = 5):
    """The fields of a joint video model config that shape a served request, at a small composite size."""
    num_observation_latents = 3
    state_history = (
        None
        if umi_lag_seconds is None
        else _joint_config.StateHistorySpec(
            lag_seconds=umi_lag_seconds,
            scaling_path="umi_statistics.json",
            encoder_hidden_dim=8,
            variant="legacy_by_lag",
        )
    )
    return types.SimpleNamespace(
        num_latent_text_slots=num_slots,
        pixel_height=32,
        pixel_width=48,
        obs_num_frames=17,
        num_obs_latents=num_observation_latents,
        latent_prompt_frame_offsets=_latent_offsets(num_observation_latents, 7, 3),
        expert_history=_joint_config.ExpertHistoryConfig(state=state_history),
    )


def test_the_worst_case_observation_is_a_zero_composite_with_the_models_history_a_state_and_the_schedule():
    model_config = _serving_model_config()

    observation = probe_peak_hbm.build_worst_case_observation(
        model_config, latent_prompt_fps=30.0, skip_latent_prompts=()
    )

    assert set(observation) == {
        _yam_policy.COMPOSITE_KEY,
        _yam_policy.HISTORY_COMPOSITE_KEY,
        "observation/state",
        "prompt",
        "prompt_schedule",
    }
    composite = observation[_yam_policy.COMPOSITE_KEY]
    assert composite.shape == (32, 48, 3)
    assert composite.dtype == np.uint8
    assert not composite.any()
    history = observation[_yam_policy.HISTORY_COMPOSITE_KEY]
    assert history.shape == (model_config.obs_num_frames - 1, 32, 48, 3)
    assert history.dtype == np.uint8
    np.testing.assert_array_equal(observation["observation/state"], _yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE)
    assert observation["prompt"] == _EPISODE_PROMPT
    assert observation["prompt_schedule"] == _worst_case_schedule(
        model_config.latent_prompt_frame_offsets, num_observation_latents=3, fps=30.0
    )


def test_the_worst_case_observation_passes_the_yam_input_transform_of_a_model_without_a_state_history():
    model_config = _serving_model_config()
    observation = probe_peak_hbm.build_worst_case_observation(
        model_config, latent_prompt_fps=30.0, skip_latent_prompts=()
    )
    inputs = _yam_inputs.YamMotInputs(
        composite_height=32, composite_width=48, state_mapping=_unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D
    )

    outputs = inputs(observation)

    assert outputs["observation_video"].shape == (3, 1, 32, 48)
    assert outputs["observation_history_video"].shape == (3, 16, 32, 48)
    assert "state_history" not in outputs
    assert outputs["state"].shape == (16,)


def test_the_worst_case_observation_carries_the_state_history_that_experts_reading_one_need():
    lag_seconds = (0.1, 0.2, 0.3)
    model_config = _serving_model_config(umi_lag_seconds=lag_seconds)
    observation = probe_peak_hbm.build_worst_case_observation(
        model_config, latent_prompt_fps=30.0, skip_latent_prompts=()
    )
    inputs = _yam_inputs.YamMotInputs(
        composite_height=32,
        composite_width=48,
        state_mapping=_unified_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
        state_history_lag_seconds=lag_seconds,
    )

    outputs = inputs(observation)

    assert outputs["state_history"].shape == (len(lag_seconds), 16)
    assert outputs["state_history_is_pad"].shape == (len(lag_seconds),)
    assert outputs["state_history_is_pad"].dtype == np.bool_
    assert not outputs["state_history_is_pad"].any()


def test_a_model_that_reads_one_prompt_has_no_worst_case_schedule():
    with pytest.raises(ValueError, match="several prompts per request"):
        probe_peak_hbm.build_worst_case_observation(
            _serving_model_config(num_slots=1), latent_prompt_fps=30.0, skip_latent_prompts=()
        )
    num_steps_beyond_the_probes_prompts = len(probe_peak_hbm._WORST_CASE_STEP_PROMPTS) + 1
    with pytest.raises(ValueError, match=rf"fewer than the {num_steps_beyond_the_probes_prompts}"):
        probe_peak_hbm.build_worst_case_observation(
            _serving_model_config(num_slots=num_steps_beyond_the_probes_prompts + 1),
            latent_prompt_fps=30.0,
            skip_latent_prompts=(),
        )
