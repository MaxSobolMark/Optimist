"""Tests for the latent-queue producer's per-batch encode."""

import dataclasses
import importlib.util
import json
import pathlib
import sys
import threading
from typing import Literal

from etils import epath
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.value_functions import heads as _heads
from optimist.value_functions import value_function as _value_function
from optimist.value_functions.networks import precomputed as _precomputed
from optimist.video_prediction import dreamzero_augmentation as _dreamzero_augmentation
from optimist.video_prediction import latent_descriptors as _descriptors
import optimist.video_prediction.backbones.ltx as _ltx_backbone
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.latents as _joint_latents
import optimist.video_prediction.joint.vae as _joint_vae
from optimist_data import latent_queue as _latent_queue
from optimist_data.rolling_fragments import checkpoint as _checkpoint
from optimist_data.rolling_fragments import plan as _plan

_SCRIPT_PATH = pathlib.Path(__file__).parent / "produce_latent_bundles.py"
_spec = importlib.util.spec_from_file_location("_produce_latent_bundles", _SCRIPT_PATH)
assert _spec is not None
assert _spec.loader is not None
producer = importlib.util.module_from_spec(_spec)
sys.modules["_produce_latent_bundles"] = producer
_spec.loader.exec_module(producer)

_FRAME_SECONDS = 0.25
_PIXELS = 16


@pytest.mark.parametrize("on_gcp", [False, True])
@pytest.mark.parametrize(
    ("queue_root", "checkpoint_dir"),
    [("gs://remote/bundles", "local"), (None, "gs://remote/state")],
)
def test_producer_rejects_unsafe_overrides_before_any_cache_or_checkpoint_io(
    monkeypatch, on_gcp, queue_root, checkpoint_dir
):
    config = producer._config.TrainConfig(
        name="local-producer",
        model=_joint_config.JointVideoModelConfig(value_loss_weight=0.0, external_video_latents=True),
        latent_queue=_latent_queue.LatentQueueConfig(root="local", num_consumer_hosts=1),
    )
    monkeypatch.setitem(producer._config._CONFIGS_DICT, config.name, config)
    args = producer.Args(
        config_name=config.name, producer_id="test", queue_root=queue_root, checkpoint_dir=checkpoint_dir, resume=True
    )
    utils = producer._training_utils
    monkeypatch.setattr(utils, "is_running_on_gcp", lambda: on_gcp)
    monkeypatch.setattr(utils, "get_current_gcp_region", lambda: "us-central1")
    monkeypatch.setattr(utils, "get_bucket_location", lambda _: ("us-east1", "region"))
    monkeypatch.setattr(utils, "require_writable_compilation_cache", lambda: pytest.fail("premature cache probe"))
    monkeypatch.setattr(producer, "_latest_shared_checkpoint_step", lambda *_: pytest.fail("premature resume"))

    with pytest.raises(ValueError, match="gs://remote/"):
        producer.main(args)


def test_producer_validates_only_the_selected_queue_but_still_checks_recipe_inputs(monkeypatch):
    config = producer._config.TrainConfig(
        name="remote-producer",
        model=_joint_config.JointVideoModelConfig(value_loss_weight=0.0, external_video_latents=True),
        latent_queue=_latent_queue.LatentQueueConfig(root="gs://unused/bundles", num_consumer_hosts=1),
        assets_base_dir="gs://inputs/assets",
    )
    monkeypatch.setitem(producer._config._CONFIGS_DICT, config.name, config)
    args = producer.Args(config_name=config.name, producer_id="test", queue_root="local", checkpoint_dir="state")
    utils = producer._training_utils
    monkeypatch.setattr(utils, "is_running_on_gcp", lambda: False)
    monkeypatch.setattr(utils, "require_writable_compilation_cache", lambda: pytest.fail("premature cache probe"))
    with pytest.raises(ValueError, match="gs://inputs/assets"):
        producer.main(args)

    monkeypatch.setitem(
        producer._config._CONFIGS_DICT, config.name, dataclasses.replace(config, assets_base_dir="assets")
    )

    def stop_before_io():
        raise InterruptedError("paths accepted")

    monkeypatch.setattr(utils, "require_writable_compilation_cache", stop_before_io)
    with pytest.raises(InterruptedError, match="paths accepted"):
        producer.main(args)


def test_one_to_one_flag_assigns_every_plan_host_a_distinct_consumer(monkeypatch):
    config = _latent_queue.LatentQueueConfig(root="local", num_consumer_hosts=64)
    args = producer.tyro.cli(
        producer.Args,
        args=["example", "--producer-id", "test", "--checkpoint-dir", "local", "--one-to-one", "--max-bundles", "3"],
    )
    monkeypatch.setattr(jax, "process_count", lambda: 64)
    targets = []
    for host in range(64):
        monkeypatch.setattr(jax, "process_index", lambda host=host: host)
        targets.append(producer._prefill_target(args, config))
    assert targets == list(range(64))
    dynamic = dataclasses.replace(args, one_to_one=False, max_bundles=None, plan_host_offset=32)
    assert producer._prefill_target(dynamic, config) is None


@pytest.mark.parametrize(
    ("process_count", "overrides", "message"),
    [
        (32, {}, "JAX processes"),
        (64, {"plan_hosts": 32}, "plan-hosts"),
        (64, {"plan_host_offset": 1}, "plan-host-offset"),
        (64, {"resume": True}, "resume"),
        (64, {"max_bundles": None}, "max-bundles"),
        (64, {"max_bundles": 0}, "max-bundles"),
        (64, {"max_bundles": 4}, "max-bundles"),
    ],
)
def test_one_to_one_rejects_incomplete_fleets_and_unfillable_queues(monkeypatch, process_count, overrides, message):
    config = _latent_queue.LatentQueueConfig(root="local", num_consumer_hosts=64, max_pending_bundles_per_host=3)
    args = producer.Args(
        config_name="example", producer_id="test", checkpoint_dir="state", one_to_one=True, max_bundles=3
    )
    monkeypatch.setattr(jax, "process_count", lambda: process_count)
    with pytest.raises(ValueError, match=message):
        producer._prefill_target(dataclasses.replace(args, **overrides), config)


def _frames(*indices: int) -> tuple[float, ...]:
    return tuple(index * _FRAME_SECONDS for index in indices)


def _anchored_history_config(
    video_augmentation: Literal["none", "dreamzero"],
) -> _joint_config.JointVideoModelConfig:
    """Three obs latents and four pred latents from one causal pass starting at frame -8."""
    obs_chunks = (_frames(-8), _frames(-7, -6, -5, -4), _frames(-3, -2, -1, 0))
    pred_tiles = tuple(_frames(*range(start, start + 4)) for start in (1, 5, 9, 13))
    return _joint_config.JointVideoModelConfig(
        # The encode never touches the value head, but a non-MoT config must declare one.
        value_function_config=_value_function.MCValueFunctionConfig(
            network_config=_precomputed.PrecomputedFeaturesNetworkConfig(
                feature_dim=64, action_horizon=4, action_conditioned=True
            ),
            head_config=_heads.RegressionHeadConfig(),
        ),
        obs_latent_descriptors=(_descriptors.VaeEncodeDescriptor(chunks=obs_chunks, emitted_slots=(0, 1, 2)),),
        pred_latent_descriptors=(
            _descriptors.VaeEncodeDescriptor(chunks=(*obs_chunks, *pred_tiles), emitted_slots=(3, 4, 5, 6)),
        ),
        obs_num_frames=9,
        pred_num_frames=16,
        prediction_video_offsets=_frames(*range(1, 17)),
        pixel_height=_PIXELS,
        pixel_width=_PIXELS,
        backbone=_ltx_backbone.LtxBackboneSpec(
            latent_channels=4, vae_temporal_downsample_factor=4, vae_spatial_downsample_factor=4
        ),
        dtype="float32",
        video_augmentation=video_augmentation,
        external_video_latents=True,
    )


class _LatentDistribution:
    def __init__(self, latents):
        self._latents = latents

    def mode(self):
        return self._latents


class _PrefixMeanVae(nnx.Module):
    """Parameter-free causal stand-in for the video VAE: latent slot k averages the first 1 + 4k frames."""

    def encode(self, x, *, return_dict=False):
        del return_dict
        batch_size, num_frames, height, width, _ = x.shape
        slots = [
            jnp.mean(x[:, : 1 + 4 * slot], axis=(1, 4))
            .reshape(batch_size, height // 4, 4, width // 4, 4)
            .mean(axis=(2, 4))
            for slot in range(1 + (num_frames - 1) // 4)
        ]
        stacked = jnp.stack(slots, axis=1)
        # Channel-last like the real VAE: [B, T_lat, H_lat, W_lat, C].
        return (_LatentDistribution(jnp.broadcast_to(stacked[..., None], (*stacked.shape, 4))),)


def _batch(*, seed: int) -> dict[str, jax.Array]:
    keys = jax.random.split(jax.random.key(seed), 3)
    return {
        "observation_video": jax.random.uniform(keys[0], (2, 3, 9, _PIXELS, _PIXELS), minval=-1.0, maxval=1.0),
        "prediction_video": jax.random.uniform(keys[1], (2, 3, 16, _PIXELS, _PIXELS), minval=-1.0, maxval=1.0),
        "image_is_pad": jnp.asarray([[False] * 16, [False] * 10 + [True] * 6]),
        "actions": jax.random.normal(keys[2], (2, 5, 3)),
    }


@pytest.mark.parametrize("video_augmentation", ["none", "dreamzero"])
def test_encode_batch_matches_the_train_step_encode(video_augmentation):
    config = _anchored_history_config(video_augmentation)
    vae_graphdef, vae_state = nnx.split(_PrefixMeanVae())
    latent_mean, latent_std = jnp.zeros((1, 4, 1, 1, 1)), jnp.ones((1, 4, 1, 1, 1))
    statics = (config.backbone, latent_mean, latent_std, jnp.float32)
    batch = _batch(seed=0)
    rng = jax.random.key(7)

    encoded = producer._encode_batch(config, vae_graphdef, statics, vae_state, batch, rng)

    observation_video, prediction_video = batch["observation_video"], batch["prediction_video"]
    if video_augmentation == "dreamzero":
        clip = _dreamzero_augmentation.augment_video_clip(
            rng, jnp.concatenate((observation_video, prediction_video), axis=2)
        )
        observation_video, prediction_video = clip[:, :, :9], clip[:, :, 9:]
    encoder = _joint_vae.VaeEncoder(config.backbone, _PrefixMeanVae(), latent_mean, latent_std, jnp.float32)
    expected_observation, expected_video = _joint_latents.encode_obs_and_prediction_latents(
        config, encoder.encode_composite_video, observation_video, prediction_video
    )
    assert set(encoded) == {"image_is_pad", "actions", "observation_latents", "video_latents", "video_latents_is_pad"}
    np.testing.assert_array_equal(encoded["observation_latents"], expected_observation)
    np.testing.assert_array_equal(encoded["video_latents"], expected_video)
    np.testing.assert_array_equal(encoded["actions"], batch["actions"])
    # The second sample's last six frames are padding, so its last two latents are too.
    np.testing.assert_array_equal(encoded["video_latents_is_pad"], [[False] * 4, [False, False, True, True]])


class _RecordingWriter:
    def __init__(self, *, release: threading.Event | None = None, error: Exception | None = None):
        self.bundles: list[tuple[dict[str, np.ndarray], dict]] = []
        self._release = release
        self._error = error

    def write(self, arrays, metadata):
        if self._release is not None:
            assert self._release.wait(timeout=10)
        if self._error is not None:
            raise self._error
        self.bundles.append((arrays, metadata))
        return f"bundle-{len(self.bundles)}"


def _bundle_steps(first_value: int) -> list[dict[str, np.ndarray]]:
    return [{"latents": np.full((2, 3), first_value + index)} for index in range(2)]


def test_background_uploader_writes_concatenated_bundles_in_order():
    writer = _RecordingWriter()
    uploader = producer._BackgroundBundleUploader(writer, max_in_flight=2)

    for bundle_index in range(3):
        uploader.submit(_bundle_steps(10 * bundle_index), {"bundle": bundle_index})
    uploader.flush()
    uploader.close()

    assert [metadata["bundle"] for _, metadata in writer.bundles] == [0, 1, 2]
    np.testing.assert_array_equal(
        writer.bundles[2][0]["latents"], np.concatenate([np.full((2, 3), 20), np.full((2, 3), 21)])
    )


def test_background_uploader_holds_at_most_max_in_flight_bundles():
    release = threading.Event()
    uploader = producer._BackgroundBundleUploader(_RecordingWriter(release=release), max_in_flight=1)
    uploader.submit(_bundle_steps(0), {})
    second_submit = threading.Thread(target=uploader.submit, args=(_bundle_steps(1), {}))

    second_submit.start()
    second_submit.join(timeout=0.2)
    assert second_submit.is_alive()
    release.set()
    second_submit.join(timeout=10)
    assert not second_submit.is_alive()
    uploader.flush()
    uploader.close()


def test_background_uploader_reraises_a_failed_upload():
    uploader = producer._BackgroundBundleUploader(_RecordingWriter(error=OSError("upload failed")), max_in_flight=2)
    uploader.submit(_bundle_steps(0), {})

    with pytest.raises(OSError, match="upload failed"):
        uploader.flush()
    uploader.close()


def test_work_queued_after_uploads_runs_only_once_every_earlier_bundle_has_uploaded():
    release = threading.Event()
    writer = _RecordingWriter(release=release)
    uploader = producer._BackgroundBundleUploader(writer, max_in_flight=2)
    uploader.submit(_bundle_steps(0), {"bundle": 0})
    uploader.submit(_bundle_steps(1), {"bundle": 1})
    uploaded_when_run = []

    after_uploads = uploader.submit_after_uploads(lambda: uploaded_when_run.append(len(writer.bundles)))
    assert not after_uploads.done()
    release.set()
    after_uploads.result(timeout=10)

    assert uploaded_when_run == [2]
    uploader.flush()
    uploader.close()


def test_work_queued_after_a_failed_upload_does_not_run():
    uploader = producer._BackgroundBundleUploader(_RecordingWriter(error=OSError("upload failed")), max_in_flight=2)
    uploader.submit(_bundle_steps(0), {})
    ran = []

    after_uploads = uploader.submit_after_uploads(lambda: ran.append(True))

    with pytest.raises(OSError, match="upload failed"):
        after_uploads.result(timeout=10)
    assert ran == []
    with pytest.raises(OSError, match="upload failed"):
        uploader.flush()
    uploader.close()


def _test_plan() -> _plan.FragmentEpochPlan:
    return _plan.FragmentEpochPlan(
        plan_id="plan",
        catalog_id="catalog",
        epoch=0,
        seed=0,
        hosts=(_plan.HostFragmentPlan(fragment_ids=("fragment",), num_transitions=8, estimated_bytes=100),),
    )


def test_failed_bundle_publication_preserves_the_last_sampler_position_and_replays_the_tail(tmp_path, monkeypatch):
    config = _latent_queue.LatentQueueConfig(root=str(tmp_path / "queue"), num_consumer_hosts=1, steps_per_bundle=2)
    storage = _latent_queue.open_storage(config)
    checkpoint_dir = epath.Path(tmp_path / "checkpoints")
    plan = _test_plan()

    def upload_and_checkpoint(first_step: int) -> None:
        # A restarted producer gets a fresh writer, including its per-process bundle counter.
        writer = _latent_queue.LatentBundleWriter(config, "test.host0", storage=storage)
        uploader = producer._BackgroundBundleUploader(writer, max_in_flight=2)
        metadata = producer.build_bundle_metadata(
            encoding_fingerprint="encoding",
            samples_per_step=2,
            num_steps=2,
            first_step=first_step,
            plan_host=0,
            config_name="test",
            state_history_contract=None,
        )

        def save_position() -> None:
            _checkpoint.save_process_state(
                checkpoint_dir,
                step=first_step + 1,
                process_index=0,
                plan=plan,
                sampler_state={"next_step": first_step + 2},
            )

        try:
            uploader.submit(_bundle_steps(first_step), metadata)
            uploader.submit_after_uploads(save_position).result(timeout=10)
        finally:
            uploader.close()

    upload_and_checkpoint(0)
    published = storage.list_names("host-")

    def interrupt_publication(source: pathlib.Path, destination: pathlib.Path) -> None:
        assert destination.suffix == ".bundle"
        assert pathlib.Path(source).stat().st_size > 0
        raise OSError("interrupted before publication")

    with monkeypatch.context() as patch:
        patch.setattr(_latent_queue.os, "link", interrupt_publication)
        with pytest.raises(OSError, match="interrupted before publication"):
            upload_and_checkpoint(2)
    assert storage.list_names("host-") == published
    resume_step = producer._latest_shared_checkpoint_step(checkpoint_dir, 0)
    assert resume_step == 1
    state = _checkpoint.load_process_state(checkpoint_dir, step=resume_step, process_index=0, plan=plan)
    upload_and_checkpoint(state["next_step"])
    assert producer._latest_shared_checkpoint_step(checkpoint_dir, 0) == 3
    bundles = [
        _latent_queue.decode_bundle(storage.read(_latent_queue.payload_name(name)))
        for name in storage.list_names("host-")
    ]
    assert [metadata["first_step"] for _, metadata in bundles] == [0, 2]
    assert [row for arrays, _ in bundles for row in arrays["latents"][:, 0]] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_resume_discards_only_this_hosts_positions_past_the_resume_step(tmp_path, monkeypatch):
    state_root = tmp_path / "rolling_fragment_state"
    for step in (10, 20, 30):
        for host in (0, 1, 2) if step < 30 else (0, 1):
            _checkpoint.save_process_state(
                epath.Path(tmp_path), step=step, process_index=host, plan=_test_plan(), sampler_state={"step": step}
            )

    def gather(own, *, stage):
        if stage == "latent producer resume step":
            assert own == 30
            return own, 30, 20
        return own, 1, 1

    monkeypatch.setattr(producer._host_coordination, "allgather_int", gather)
    resume_step = producer._latest_shared_checkpoint_step(tmp_path, 0)
    assert resume_step == 20
    discarded = producer._discard_states_after(tmp_path, 0, resume_step)

    assert discarded == [30]
    assert not (state_root / "30" / "process-00000.json").exists()
    assert (state_root / "30" / "process-00001.json").exists()
    assert (state_root / "20" / "process-00000.json").exists()
    assert producer._discard_states_after(pathlib.Path(tmp_path / "missing"), 0, None) == []


def test_resume_preserves_newer_sidecars_when_the_shared_position_is_corrupt(tmp_path):
    root = epath.Path(tmp_path)
    for step in (20, 30):
        _checkpoint.save_process_state(
            root, step=step, process_index=0, plan=_test_plan(), sampler_state={"step": step}
        )
    shared = _checkpoint.state_path(root, step=20, process_index=0)
    payload = json.loads(shared.read_text())
    payload["sampler"]["step"] = 19
    shared.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        producer._discard_states_after(root, 0, 20)
    assert _checkpoint.load_process_state(root, step=30, process_index=0, plan=_test_plan()) == {"step": 30}


def test_resume_refuses_to_discard_another_hosts_progress_when_this_host_has_no_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(producer._host_coordination, "allgather_int", lambda own, *, stage: (own, 20))
    with pytest.raises(RuntimeError, match="Only some producer hosts"):
        producer._latest_shared_checkpoint_step(tmp_path, 0)


@pytest.mark.parametrize("host", [0, 1])
def test_hosts_reject_a_resume_point_pruned_before_another_host_finished_saving(tmp_path, monkeypatch, host):
    # With retention one, host zero can already have pruned step 20 when host one crashes writing step 30.
    for index, step in enumerate((30, 20)):
        path = _checkpoint.state_path(tmp_path, step=step, process_index=index)
        path.parent.mkdir(parents=True)
        path.write_text("{}")

    def gather(own, *, stage):
        values = (30, 20) if stage == "latent producer resume step" else (0, 1)
        assert own == values[host]
        return values

    monkeypatch.setattr(producer._host_coordination, "allgather_int", gather)
    with pytest.raises(RuntimeError, match=r"missing.*step 20"):
        producer._latest_shared_checkpoint_step(tmp_path, host)
    assert _checkpoint.state_path(tmp_path, step=30, process_index=0).exists()


@dataclasses.dataclass(frozen=True)
class _UmiModelConfig(_joint_config.JointVideoModelConfig):
    """A joint model config that skips the model's own validation, which UMI proprio ties to an LTX backbone.

    The bundle metadata under test reads only the state-history contract the UMI settings define.
    """

    def __post_init__(self) -> None:
        """Skips the joint model's own validation."""


def _model_config_with_umi_proprio() -> _joint_config.JointVideoModelConfig:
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
    return _UmiModelConfig(
        value_function_config=None,
        mot_config=MoTSpec(experts=(flow,)),
        predict_actions=True,
        action_gripper_conditioning=True,
        expert_history=_joint_config.ExpertHistoryConfig(
            state=_joint_config.StateHistorySpec(
                lag_seconds=(0.1, 0.2),
                scaling_path="umi_statistics.json",
                encoder_hidden_dim=8,
                variant="legacy_by_lag",
            )
        ),
    )


def _bundle_metadata(contract) -> dict:
    return producer.build_bundle_metadata(
        encoding_fingerprint="fingerprint",
        samples_per_step=64,
        num_steps=32,
        first_step=0,
        plan_host=3,
        config_name="config",
        state_history_contract=contract,
    )


def test_the_state_history_contract_is_stamped_on_a_bundle_only_when_the_model_has_one():
    umi_config = _model_config_with_umi_proprio()
    legacy_config = dataclasses.replace(umi_config, expert_history=_joint_config.ExpertHistoryConfig())

    stamped = _bundle_metadata(umi_config.expert_state_history_contract)
    _, decoded = _latent_queue.decode_bundle(_latent_queue.encode_bundle({"a": np.zeros((2, 1))}, stamped))

    assert decoded["state_history_contract"] == umi_config.expert_state_history_contract
    assert "state_history_contract" not in _bundle_metadata(legacy_config.expert_state_history_contract)
    assert set(stamped) - {"state_history_contract"} == set(_bundle_metadata(None))


def test_the_normalization_scheme_is_stamped_on_a_bundle_only_when_it_is_not_z_score():
    metadata = {
        scheme: producer.build_bundle_metadata(
            encoding_fingerprint="fingerprint",
            samples_per_step=64,
            num_steps=32,
            first_step=0,
            plan_host=3,
            config_name="config",
            state_history_contract=None,
            normalization_scheme=scheme,
        )
        for scheme in ("zscore", "quantile")
    }

    assert metadata["zscore"] == _bundle_metadata(None)
    assert "normalization_scheme" not in metadata["zscore"]
    assert metadata["quantile"] == {**_bundle_metadata(None), "normalization_scheme": "quantile"}
    _, decoded = _latent_queue.decode_bundle(_latent_queue.encode_bundle({"a": np.zeros((2, 1))}, metadata["quantile"]))
    assert decoded["normalization_scheme"] == "quantile"


_CONTRACT = _joint_config.StateHistoryLayout("legacy_by_lag", (0.1, 0.2)).data_contract()
_PAD_KEY = str(_CONTRACT["is_pad_key"])


def _steps_with_history(*shapes: tuple[int, ...]) -> list[dict[str, np.ndarray]]:
    """Steps whose state history has `shapes` (samples, lags, state width) and whose lags are all real."""
    return [
        {
            "state_history": np.zeros(shape, dtype=np.float32),
            _PAD_KEY: np.zeros(shape[:2], dtype=np.bool_),
        }
        for shape in shapes
    ]


def test_a_bundle_must_carry_a_state_history_exactly_when_the_model_has_a_contract():
    producer.check_bundle_state_history(_steps_with_history((4, 2, 16), (4, 2, 16)), _CONTRACT)
    producer.check_bundle_state_history([{"latents": np.zeros((4, 3))}], None)

    with pytest.raises(ValueError, match="carries no state_history"):
        producer.check_bundle_state_history([{"latents": np.zeros((4, 3))}], _CONTRACT)
    with pytest.raises(ValueError, match="has no state-history contract"):
        producer.check_bundle_state_history(_steps_with_history((4, 2, 16)), None)
    with pytest.raises(ValueError, match="rows have shape"):
        producer.check_bundle_state_history(_steps_with_history((4, 2, 16), (4, 3, 16)), _CONTRACT)
    with pytest.raises(ValueError, match="rows have shape"):
        producer.check_bundle_state_history(_steps_with_history((4, 2, 14)), _CONTRACT)


def _steps_with_history_and_pad_mask(
    pad_mask_shape: tuple[int, ...] = (4, 2), pad_mask_dtype: type = np.bool_
) -> list[dict[str, np.ndarray]]:
    return [
        {
            "state_history": np.zeros((4, 2, 16), dtype=np.float32),
            _PAD_KEY: np.zeros(pad_mask_shape, dtype=pad_mask_dtype),
        }
    ]


def test_a_state_history_mask_cannot_shift_samples_between_steps_with_the_same_combined_row_count():
    steps = _steps_with_history((4, 2, 16), (4, 2, 16))
    steps[0][_PAD_KEY] = np.zeros((3, 2), dtype=np.bool_)
    steps[1][_PAD_KEY] = np.zeros((5, 2), dtype=np.bool_)
    with pytest.raises(ValueError, match="state_history_is_pad"):
        producer.check_bundle_state_history(steps, _CONTRACT)


def test_the_contract_needs_a_bool_pad_mask_with_a_flag_per_lag():
    producer.check_bundle_state_history(_steps_with_history_and_pad_mask(), _CONTRACT)

    with pytest.raises(ValueError, match="state_history_is_pad is missing"):
        producer.check_bundle_state_history([{"state_history": np.zeros((4, 2, 16), dtype=np.float32)}], _CONTRACT)
    with pytest.raises(ValueError, match="rows of shape"):
        producer.check_bundle_state_history(_steps_with_history_and_pad_mask((4, 3)), _CONTRACT)
    float_mask_steps = _steps_with_history_and_pad_mask(pad_mask_dtype=np.float32)
    with pytest.raises(ValueError, match="must be a bool array"):
        producer.check_bundle_state_history(float_mask_steps, _CONTRACT)


def test_producer_steps_per_bundle_covers_a_bundle_with_whole_producer_steps():
    batch_size, num_consumer_hosts, steps_per_bundle = 512, 8, 32
    trainer_samples_per_step = batch_size // num_consumer_hosts

    def geometry(**overrides):
        return {
            "batch_size": batch_size,
            "num_consumer_hosts": num_consumer_hosts,
            "steps_per_bundle": steps_per_bundle,
            "samples_per_chip": 16,
            "local_device_count": 4,
            **overrides,
        }

    # A producer step as large as the trainer's host step makes one producer step per trainer step.
    assert trainer_samples_per_step == 16 * 4
    assert producer.producer_steps_per_bundle(**geometry()) == steps_per_bundle
    assert producer.producer_steps_per_bundle(**geometry(samples_per_chip=32)) == steps_per_bundle // 2
    with pytest.raises(ValueError, match="must split over"):
        producer.producer_steps_per_bundle(**geometry(batch_size=batch_size + 4))
    with pytest.raises(ValueError, match="multiple of the trainer's"):
        producer.producer_steps_per_bundle(**geometry(samples_per_chip=8))
    with pytest.raises(ValueError, match="divide the"):
        producer.producer_steps_per_bundle(**geometry(samples_per_chip=48, steps_per_bundle=2))


def test_a_worker_assembles_the_configured_batch_or_else_a_whole_trainer_host_step():
    assert producer.producer_worker_batch_size(configured_worker_batch_size=None, trainer_samples_per_step=128) == 128
    assert producer.producer_worker_batch_size(configured_worker_batch_size=32, trainer_samples_per_step=128) == 32
    assert producer.producer_worker_batch_size(configured_worker_batch_size=128, trainer_samples_per_step=128) == 128


@pytest.mark.parametrize("configured_worker_batch_size", [0, -32, 48, 256])
def test_a_worker_batch_that_does_not_divide_the_trainer_host_step_is_rejected(configured_worker_batch_size):
    with pytest.raises(ValueError, match="positive and divide the trainer's 128-sample host step"):
        producer.producer_worker_batch_size(
            configured_worker_batch_size=configured_worker_batch_size, trainer_samples_per_step=128
        )
