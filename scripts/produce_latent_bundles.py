"""Fill a training config's latent queue: run its data path and video encode, and upload latent bundles.

Each producer host runs one rolling-fragment plan host (`--plan-host-offset` plus its JAX process
index) and encodes `--samples-per-chip` samples per local chip per step. The trainer never reads the
plan, so it is built for the producer fleet rather than the trainer: one v5e-128 (32 hosts) runs a
32-host plan, or two v5e-64 pods take offsets 0 and 16 of it. Producers whose plan-host ranges tile
the plan together cover the epoch exactly once. Every batch gets the config's
pixel augmentation and the model's own joint observation+prediction VAE encode. The latents, their
pad mask and every non-pixel field accumulate into bundles of `latent_queue.steps_per_bundle`
trainer-host steps, each uploaded to the trainer host with the fewest waiting tickets by default. Use one fresh
queue root per run, shared by all producers and the trainer. Only reuse that root when resuming.
The trainer retains claimed payloads until its checkpoint commits. See `optimist_data.latent_queue`.

Each step's encode runs on the TPUs while the host fetches and transfers the next batch, and bundles
upload from a background thread. Every `--checkpoint-every-bundles` bundles, each host durably records
its sampler position in `--checkpoint-dir` once the bundles covering it have uploaded. `--resume` continues from the latest
position all hosts share, repeating at most the bundles produced since then.

Without a rolling-fragment plan (e.g. a GPU cluster reading local data), the producer samples the
config's ordinary loader independently of any other producer.

Usage, on every host of a producer pod:
  uv run scripts/produce_latent_bundles.py CONFIG --producer-id pod_a --plan-host-offset 0 \\
      --checkpoint-dir /path/to/checkpoints/QUEUE/pod_a --tpu-run [--resume]
"""

import collections
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
import functools
import logging
from typing import Any

import etils.epath as epath
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import tyro

import optimist.training.config as _config
import optimist.training.data_loader as _data_loader
import optimist.training.init_state as _init_state
import optimist.training.logging_utils as _logging
import optimist.training.sharding as _sharding
import optimist.training.utils as _training_utils
from optimist.video_prediction import dreamzero_augmentation as _dreamzero_augmentation
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.latents as _joint_latents
import optimist.video_prediction.joint.mesh as _joint_mesh
import optimist.video_prediction.joint.vae as _joint_vae
import optimist.video_prediction.ltx_text_encoder as _ltx_text_encoder
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data.data_config import normalization_scheme_of
import optimist_data.host_coordination as _host_coordination
import optimist_data.latent_queue as _latent_queue
from optimist_data.rolling_fragments import checkpoint as _checkpoint

_PIXEL_KEYS = ("observation_video", "prediction_video")


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: tyro.conf.Positional[str]
    """Training config whose `latent_queue` this producer fills; the trainer runs the same config."""
    producer_id: str
    """Unique among concurrent producers; stamped into bundle names."""
    checkpoint_dir: str
    """Where this producer records its sampler positions (a shared filesystem or a gs:// path)."""
    plan_hosts: int = 64
    """Host count of the config's rolling-fragment plan, checked against the plan."""
    plan_host_offset: int = 0
    """First rolling-fragment plan host this producer runs; host i runs plan host offset + i."""
    samples_per_chip: int = 8
    """Samples each chip encodes per step. The encode's cost per sample falls with this (on v5e,
    226 ms at 8 versus 278 ms at 4), as long as it fits in HBM."""
    resume: bool = False
    checkpoint_every_bundles: int = 4
    checkpoints_to_keep: int = 3
    """Newest sampler positions each host keeps. Resume uses the newest position every host recorded,
    and hosts save in lockstep, so a few suffice; each position is tens of MB per producer."""
    seed: int = 0
    """Folded with the plan host and step into each batch's augmentation key."""
    tpu_run: bool = False
    slurm_run: bool = False
    max_bundles: int | None = None
    """Stop after this many bundles per host (smoke tests); by default run until the plan is exhausted."""
    one_to_one: bool = False
    """Prefill a fresh queue before training. Each plan host writes only to the matching trainer host.
    Requires one producer per trainer host and a --max-bundles limit within the queue's capacity."""
    queue_root: str | None = None
    """Upload bundles here instead of the config's `latent_queue.root`, e.g. a scratch queue for profiling."""
    profile_log_dir: str | None = None
    """When set, capture a JAX profiler trace of `profile_num_steps` producer steps into this directory."""
    profile_skip_steps: int = 20
    """Producer steps to run before the trace starts, so it misses compilation and loader warmup."""
    profile_num_steps: int = 3


def _encode_batch(
    model_config: _joint_config.JointVideoModelConfig,
    vae_graphdef: nnx.GraphDef,
    encoder_statics: tuple,
    vae_state: nnx.State,
    batch: dict[str, jax.Array],
    rng: jax.Array,
) -> dict[str, jax.Array]:
    """Augment and encode one global batch exactly as the train step does on the raw-video path. With
    `external_successor_observation_latents`, also encode the successor observation's latents from the augmented
    prediction video; the train step has no encode of its own for them."""
    backbone, latent_mean, latent_std, dtype = encoder_statics
    encoder = _joint_vae.VaeEncoder(backbone, nnx.merge(vae_graphdef, vae_state), latent_mean, latent_std, dtype)
    observation_video = jnp.asarray(batch["observation_video"], dtype=dtype)
    prediction_video = jnp.asarray(batch["prediction_video"], dtype=dtype)
    if model_config.video_augmentation != "none":
        observation_frames = observation_video.shape[2]
        clip = jnp.concatenate((observation_video, prediction_video), axis=2)
        augmented = _dreamzero_augmentation.augment_video_clip(
            rng, clip, crop=model_config.video_augmentation == "dreamzero"
        )
        observation_video, prediction_video = augmented[:, :, :observation_frames], augmented[:, :, observation_frames:]
    observation_latents, video_latents = _joint_latents.encode_obs_and_prediction_latents(
        model_config, encoder.encode_composite_video, observation_video, prediction_video
    )
    encoded = {key: value for key, value in batch.items() if key not in _PIXEL_KEYS}
    encoded["observation_latents"] = observation_latents
    encoded["video_latents"] = video_latents
    if model_config.external_successor_observation_latents:
        encoded["next_observation_latents"] = _joint_latents.encode_successor_observation_latents(
            model_config, encoder.encode_composite_video, prediction_video
        )
    if model_config.mask_padded_frames:
        encoded["video_latents_is_pad"] = _joint_latents.video_latents_pad_mask(model_config, batch["image_is_pad"])
    return encoded


def samples_per_trainer_host_step(*, batch_size: int, num_consumer_hosts: int) -> int:
    """Samples one trainer host consumes per step: its share of a trainer batch of `batch_size`."""
    if batch_size % num_consumer_hosts:
        raise ValueError(f"batch_size {batch_size} must split over the queue's {num_consumer_hosts} trainer hosts.")
    return batch_size // num_consumer_hosts


def samples_per_producer_step(*, samples_per_chip: int, local_device_count: int) -> int:
    """Samples one producer host computes per step."""
    return samples_per_chip * local_device_count


def producer_steps_per_bundle(
    *, batch_size: int, num_consumer_hosts: int, steps_per_bundle: int, samples_per_chip: int, local_device_count: int
) -> int:
    """Producer steps that make one bundle, for a trainer batch of `batch_size` over `num_consumer_hosts` hosts.

    A bundle holds whole producer steps and whole trainer-host steps (including the plan's final partial
    bundle), so each producer step must be a multiple of a trainer host's step and the bundle a multiple of the
    producer step; anything else raises.
    """
    trainer_samples_per_step = samples_per_trainer_host_step(
        batch_size=batch_size, num_consumer_hosts=num_consumer_hosts
    )
    producer_samples_per_step = samples_per_producer_step(
        samples_per_chip=samples_per_chip, local_device_count=local_device_count
    )
    bundle_samples = steps_per_bundle * trainer_samples_per_step
    if bundle_samples % producer_samples_per_step or producer_samples_per_step % trainer_samples_per_step:
        raise ValueError(
            f"A {producer_samples_per_step}-sample producer step must be a multiple of the trainer's "
            f"{trainer_samples_per_step}-sample host step and divide the {bundle_samples}-sample bundle."
        )
    return bundle_samples // producer_samples_per_step


def producer_worker_batch_size(*, configured_worker_batch_size: int | None, trainer_samples_per_step: int) -> int:
    """Samples each DataLoader worker assembles into one batch: the config's choice, else a trainer host step.

    Either way it is independent of `--samples-per-chip`, so the shared memory the workers' finished batches hold
    stays what the config's `num_workers` and `prefetch_factor` were sized for. A producer step is a whole number of
    trainer host steps (see `producer_steps_per_bundle`), so a configured size that divides the host step also
    divides the producer step.
    """
    if configured_worker_batch_size is None:
        return trainer_samples_per_step
    if configured_worker_batch_size <= 0 or trainer_samples_per_step % configured_worker_batch_size:
        raise ValueError(
            f"dataloader_worker_batch_size {configured_worker_batch_size} must be positive and divide the trainer's "
            f"{trainer_samples_per_step}-sample host step."
        )
    return configured_worker_batch_size


def build_bundle_metadata(
    *,
    encoding_fingerprint: str,
    samples_per_step: int,
    num_steps: int,
    first_step: int,
    plan_host: int,
    config_name: str,
    state_history_contract: Mapping[str, object] | None,
    normalization_scheme: str = "zscore",
) -> dict[str, Any]:
    """The JSON header metadata of one bundle.

    The state-history contract is stamped only when configured, and the normalization scheme only when it is not
    z-score, so bundles of z-score runs keep the metadata they have always had.
    """
    metadata: dict[str, Any] = {
        "encoding_fingerprint": encoding_fingerprint,
        "samples_per_step": samples_per_step,
        "num_steps": num_steps,
        "first_step": first_step,
        "plan_host": plan_host,
        "config_name": config_name,
    }
    if state_history_contract is not None:
        metadata["state_history_contract"] = state_history_contract
    if normalization_scheme != "zscore":
        metadata["normalization_scheme"] = normalization_scheme
    return metadata


def check_bundle_state_history(
    bundle_steps: Sequence[Mapping[str, np.ndarray]], state_history_contract: Mapping[str, object] | None
) -> None:
    """Raise unless the bundle's `state_history` arrays exist exactly when the model's contract asks for them.

    The trainer rejects a bundle whose contract differs from its own, but a producer that stamps a contract on
    arrays that do not match it would only be found out there, one bundle at a time.
    """
    for step_arrays in bundle_steps:
        if state_history_contract is None:
            if "state_history" in step_arrays:
                raise ValueError(
                    "The batch carries state_history, but the model's config has no state-history contract."
                )
            continue
        if "state_history" not in step_arrays:
            raise ValueError("The model's config has a state-history contract, but the batch carries no state_history.")
        _latent_queue.validate_state_history(step_arrays, state_history_contract, source="Producer batch")


def _host_local_rows(array: jax.Array) -> np.ndarray:
    """This host's rows of a batch-sharded global array, in global order."""
    shards = sorted(array.addressable_shards, key=lambda shard: shard.index[0].start or 0)
    return np.concatenate([np.asarray(shard.data) for shard in shards], axis=0)


class _BackgroundBundleUploader:
    """Uploads bundles from a worker thread so the TPUs keep encoding while a bundle uploads.

    Holds at most `max_in_flight` bundles in host memory: `submit` waits while that many are still
    uploading, and `flush` waits for all of them. Both re-raise the first failed upload. Work queued with
    `submit_after_uploads` runs on the same thread once every bundle submitted before it has uploaded.
    """

    def __init__(self, writer: _latent_queue.LatentBundleWriter, *, max_in_flight: int) -> None:
        if max_in_flight < 1:
            raise ValueError(f"max_in_flight must be positive, got {max_in_flight}.")
        self._writer = writer
        self._max_in_flight = max_in_flight
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="bundle_upload")
        self._in_flight: collections.deque[concurrent.futures.Future[str]] = collections.deque()

    def submit(self, bundle_steps: list[dict[str, np.ndarray]], metadata: dict[str, Any]) -> None:
        while len(self._in_flight) >= self._max_in_flight:
            self._in_flight.popleft().result()
        self._in_flight.append(self._executor.submit(self._write, bundle_steps, metadata))

    def flush(self) -> None:
        while self._in_flight:
            self._in_flight.popleft().result()

    def submit_after_uploads(self, function: Callable[[], None]) -> concurrent.futures.Future[None]:
        """Run `function` on the upload thread after every bundle submitted so far has uploaded.

        A failed preceding upload fails the returned future instead of running `function`.
        """
        preceding_uploads = tuple(self._in_flight)

        def run_after_uploads() -> None:
            for upload in preceding_uploads:
                upload.result()
            function()

        return self._executor.submit(run_after_uploads)

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def _write(self, bundle_steps: list[dict[str, np.ndarray]], metadata: dict[str, Any]) -> str:
        arrays = {key: np.concatenate([batch_step[key] for batch_step in bundle_steps]) for key in bundle_steps[0]}
        return self._writer.write(arrays, metadata)


def _latest_shared_checkpoint_step(checkpoint_dir: epath.Path, plan_host_index: int) -> int | None:
    """Choose the slowest host's latest position only if every producer host still has it."""
    own_steps = _checkpoint.process_state_paths(checkpoint_dir, process_index=plan_host_index)
    latest_by_host = _host_coordination.allgather_int(max(own_steps, default=-1), stage="latent producer resume step")
    resume_step = min(latest_by_host)
    most_recent = max(latest_by_host)
    if most_recent < 0:
        return None
    if resume_step < 0:
        raise RuntimeError(
            f"Only some producer hosts have sampler checkpoints under {checkpoint_dir}: {latest_by_host}."
        )
    if most_recent != resume_step:
        # A faster host may already have pruned the selected step. All hosts must agree before any discard newer data.
        present = _host_coordination.allgather_int(
            int(resume_step in own_steps), stage="latent producer resume availability"
        )
        if not all(present):
            missing = [index for index, available in enumerate(present) if not available]
            raise RuntimeError(
                f"Cannot resume from {checkpoint_dir}: missing sampler state for step {resume_step} "
                f"on producer processes {missing}. The latest steps are {latest_by_host}."
            )
    return resume_step


def _discard_states_after(checkpoint_dir: epath.Path, plan_host_index: int, resume_step: int | None) -> list[int]:
    """Delete this host's sampler positions newer than `resume_step`, which the resumed run regenerates.

    A producer that stopped while its hosts were saving can leave some hosts one position ahead of
    the shared resume point; that position is saved again after the resume, and with different
    contents, which the checkpoint writer refuses.
    """
    if resume_step is not None:
        # Run after the loader restores the plan on each host. Require every host to confirm a valid durable
        # resume point before any host removes newer sidecars, including when the sampler was explicitly reset.
        _host_coordination.run_coordinated(
            "latent producer resume validation",
            lambda: _checkpoint.load_process_epoch(checkpoint_dir, step=resume_step, process_index=plan_host_index),
            timeout_ms=20 * 60 * 1000,
        )
    discarded = []
    for step, sidecar in _checkpoint.process_state_paths(checkpoint_dir, process_index=plan_host_index).items():
        if resume_step is None or step > resume_step:
            sidecar.unlink()
            discarded.append(step)
    return sorted(discarded)


def _prefill_target(args: Args, queue: _latent_queue.LatentQueueConfig) -> int | None:
    if not args.one_to_one:
        return None
    if args.resume or args.plan_host_offset != 0:
        raise ValueError("--one-to-one requires a fresh run without --resume and --plan-host-offset 0.")
    if args.plan_hosts != queue.num_consumer_hosts or jax.process_count() != queue.num_consumer_hosts:
        raise ValueError(f"--one-to-one requires --plan-hosts {queue.num_consumer_hosts} and that many JAX processes.")
    if args.max_bundles is None or not 1 <= args.max_bundles <= queue.max_pending_bundles_per_host:
        raise ValueError(f"--one-to-one requires --max-bundles between 1 and {queue.max_pending_bundles_per_host}.")
    return jax.process_index()


def main(args: Args) -> None:
    if args.checkpoints_to_keep < 1:
        raise ValueError(f"checkpoints_to_keep must be at least 1, got {args.checkpoints_to_keep}.")

    def producer_paths(config: _config.TrainConfig) -> _config.TrainConfig:
        queue = config.latent_queue
        if queue is not None and args.queue_root is not None:
            queue = dataclasses.replace(queue, root=args.queue_root)
        return dataclasses.replace(config, latent_queue=queue, checkpoint_dir_override=args.checkpoint_dir)

    # Validate the paths the writer and sampler will use before even probing the compilation cache.
    config = _config.get_config(args.config_name, transform_before_validation=producer_paths)
    queue_config = config.latent_queue
    if queue_config is None:
        raise ValueError(f"Config {args.config_name} has no latent_queue to produce for.")
    model_config = config.model
    if not model_config.external_video_latents:
        raise ValueError("Latent-queue producers need model.external_video_latents=True.")
    _training_utils.require_writable_compilation_cache()
    if args.tpu_run or args.slurm_run:
        jax.distributed.initialize(initialization_timeout=1200, heartbeat_timeout_seconds=1800)
    target_host = _prefill_target(args, queue_config)
    num_producer_steps_per_bundle = producer_steps_per_bundle(
        batch_size=config.batch_size,
        num_consumer_hosts=queue_config.num_consumer_hosts,
        steps_per_bundle=queue_config.steps_per_bundle,
        samples_per_chip=args.samples_per_chip,
        local_device_count=jax.local_device_count(),
    )
    trainer_samples_per_step = samples_per_trainer_host_step(
        batch_size=config.batch_size, num_consumer_hosts=queue_config.num_consumer_hosts
    )
    producer_samples_per_step = samples_per_producer_step(
        samples_per_chip=args.samples_per_chip, local_device_count=jax.local_device_count()
    )
    state_history_contract = model_config.expert_state_history_contract
    normalization_scheme = normalization_scheme_of(config.data)
    producer_config = dataclasses.replace(
        config,
        batch_size=producer_samples_per_step * jax.process_count(),
        dataloader_worker_batch_size=producer_worker_batch_size(
            configured_worker_batch_size=config.dataloader_worker_batch_size,
            trainer_samples_per_step=trainer_samples_per_step,
        ),
        fsdp_devices=1,
        tpu_run=args.tpu_run,
        slurm_run=args.slurm_run,
    )
    mesh = _sharding.make_mesh(num_fsdp_devices=1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    plan_host_index = args.plan_host_offset + jax.process_index()
    checkpoint_dir = producer_config.checkpoint_dir
    resume_step = _latest_shared_checkpoint_step(checkpoint_dir, plan_host_index) if args.resume else None
    logging.info(
        "Latent producer %s: plan host %d, resuming after step %s.", args.producer_id, plan_host_index, resume_step
    )
    data_loader, coordinator = _data_loader.create_data_loader_for_training(
        producer_config,
        sharding=data_sharding,
        resume_step=resume_step,
        validate_training_length=False,
        latent_producer_plan_host_offset=args.plan_host_offset,
    )
    if coordinator is not None and coordinator.num_plan_hosts != args.plan_hosts:
        raise ValueError(
            f"The rolling-fragment plan has {coordinator.num_plan_hosts} hosts, not --plan-hosts {args.plan_hosts}."
        )
    if discarded_steps := _discard_states_after(checkpoint_dir, plan_host_index, resume_step):
        logging.info("Discarded sampler positions %s past the resume step.", discarded_steps)
    encoder = _joint_vae.load_vae_encoder(model_config, _joint_mesh.build_maxdiffusion_mesh(model_config))
    vae_graphdef, vae_state = nnx.split(encoder.vae)
    # Every process holds the same VAE, including module RNG keys already on a local device, which device_put
    # cannot place on other processes' devices.
    vae_state = _init_state.place_process_replicated_arrays(
        vae_state, jax.tree.map(lambda _: replicated_sharding, vae_state)
    )
    encode = jax.jit(
        _joint_mesh.with_maxdiffusion_axis_rules(
            functools.partial(
                _encode_batch,
                model_config,
                vae_graphdef,
                (encoder.backbone, encoder.latent_mean, encoder.latent_std, encoder.dtype),
            )
        ),
        in_shardings=(replicated_sharding, data_sharding, replicated_sharding),
        out_shardings=data_sharding,
    )
    # With an online text encoder the loader packs prompt token ids; encoding them here puts the text features in
    # every bundle.
    text_encoder = None
    if isinstance(config.data, _config.JointLeRobotDataConfig) and config.data.online_text_encoder is not None:
        text_encoder = _ltx_text_encoder.OnlineLtxTextEncoder(config.data.online_text_encoder, mesh)
    writer = _latent_queue.LatentBundleWriter(
        queue_config, f"{args.producer_id}.host{plan_host_index}", target_host=target_host
    )
    base_key = jax.random.fold_in(jax.random.key(args.seed), plan_host_index)
    first_step = 0 if resume_step is None else resume_step + 1
    # Steps are numbered across epochs, as the trainer numbers them; `last_step` is the current epoch's last.
    last_step = None if coordinator is None else first_step + coordinator.num_remaining_batches - 1

    _lerobot_loader.configure_worker_environment(num_workers=producer_config.num_workers, tpu_run=args.tpu_run)
    data_iter = iter(data_loader)
    uploader = _BackgroundBundleUploader(writer, max_in_flight=2)
    bundle_steps: list[dict[str, np.ndarray]] = []
    bundle_first_step = first_step
    num_bundles = 0
    committed_checkpoint_steps: collections.deque[int] = collections.deque()
    # A sampler position is durably written on the upload thread once the bundles it covers have uploaded,
    # so the TPUs keep encoding instead of idling through the uploads; it is committed here once written.
    pending_checkpoint: tuple[int, concurrent.futures.Future[None]] | None = None

    def commit_written_checkpoint(*, wait: bool) -> None:
        nonlocal pending_checkpoint
        if pending_checkpoint is None or not (wait or pending_checkpoint[1].done()):
            return
        assert coordinator is not None
        checkpoint_step, written = pending_checkpoint
        written.result()
        pending_checkpoint = None
        coordinator.commit_checkpoint_state(checkpoint_step)
        committed_checkpoint_steps.append(checkpoint_step)
        while len(committed_checkpoint_steps) > args.checkpoints_to_keep:
            coordinator.delete_committed_checkpoint_state(committed_checkpoint_steps.popleft())

    step = first_step
    # The step whose encode is running on the TPUs; its outputs are collected after the next step dispatches.
    in_flight: tuple[int, dict[str, jax.Array]] | None = None
    profile_start = first_step + args.profile_skip_steps
    profiler_active = False
    try:
        while True:
            if args.profile_log_dir is not None and step == profile_start:
                jax.profiler.start_trace(args.profile_log_dir)
                profiler_active = True
                logging.info(
                    "Profiling producer steps %d-%d to %s.",
                    step,
                    step + args.profile_num_steps - 1,
                    args.profile_log_dir,
                )
            with (
                jax.profiler.StepTraceAnnotation("producer_step", step_num=step)
                if profiler_active
                else contextlib.nullcontext()
            ):
                dispatched = None
                # Also after the epoch's last dispatch, so that the epoch's last checkpoint counts its last batch
                # consumed; acknowledging twice is a no-op.
                data_loader.acknowledge_consumed_batch()
                if last_step is None or step <= last_step:
                    with jax.profiler.TraceAnnotation("next_batch"):
                        batch = next(data_iter)
                    with jax.profiler.TraceAnnotation("encode_dispatch"), _sharding.set_mesh(mesh):
                        if text_encoder is not None:
                            batch = text_encoder.attach_packed_text_embeddings(batch)
                        dispatched = (step, encode(vae_state, batch, jax.random.fold_in(base_key, step)))
                if in_flight is not None:
                    collected_step, encoded = in_flight
                    with jax.profiler.TraceAnnotation("encode_wait_and_device_to_host"):
                        bundle_steps.append({key: _host_local_rows(value) for key, value in encoded.items()})
                    if len(bundle_steps) == num_producer_steps_per_bundle or collected_step == last_step:
                        bundle_metadata = build_bundle_metadata(
                            encoding_fingerprint=producer_config.video_latent_encoding_fingerprint,
                            samples_per_step=trainer_samples_per_step,
                            num_steps=len(bundle_steps) * producer_samples_per_step // trainer_samples_per_step,
                            first_step=bundle_first_step,
                            plan_host=plan_host_index,
                            config_name=args.config_name,
                            state_history_contract=state_history_contract,
                            normalization_scheme=normalization_scheme,
                        )
                        check_bundle_state_history(bundle_steps, state_history_contract)
                        with jax.profiler.TraceAnnotation("submit_bundle"):
                            uploader.submit(bundle_steps, bundle_metadata)
                        num_bundles += 1
                        bundle_steps = []
                        bundle_first_step = collected_step + 1
                        if coordinator is not None and (
                            num_bundles % args.checkpoint_every_bundles == 0 or collected_step == last_step
                        ):
                            # The dispatched step's batch is not acknowledged yet, so the snapshot requeues it.
                            with jax.profiler.TraceAnnotation("checkpoint_sampler"):
                                commit_written_checkpoint(wait=True)
                                sampler_state = coordinator.snapshot_sampler_state(collected_step)
                                pending_checkpoint = (
                                    collected_step,
                                    uploader.submit_after_uploads(
                                        functools.partial(
                                            coordinator.save_checkpoint_state,
                                            collected_step,
                                            sampler_state=sampler_state,
                                        )
                                    ),
                                )
                commit_written_checkpoint(wait=False)
                in_flight = dispatched
            if profiler_active and step + 1 == profile_start + args.profile_num_steps:
                jax.profiler.stop_trace()
                profiler_active = False
                logging.info("Stopped the producer profile after step %d.", step)
            if args.max_bundles is not None and num_bundles >= args.max_bundles:
                break
            if in_flight is None:
                if not (
                    config.rolling_fragment_repeat_epochs and coordinator is not None and coordinator.epoch_complete
                ):
                    break
                # The epoch's last bundle and the checkpoint at its last step are written; the next epoch starts
                # at `step`, the step after it.
                uploader.flush()
                commit_written_checkpoint(wait=True)
                data_loader, coordinator = _data_loader.advance_rolling_fragment_epoch(
                    producer_config,
                    sharding=data_sharding,
                    data_iterator=data_iter,
                    data_loader=data_loader,
                    coordinator=coordinator,
                    latent_producer_plan_host_offset=args.plan_host_offset,
                )
                data_iter = iter(data_loader)
                last_step = step + coordinator.num_remaining_batches - 1
                logging.info(
                    "Latent producer %s: epoch %d covers steps %d-%d.",
                    args.producer_id,
                    coordinator.epoch,
                    step,
                    last_step,
                )
                continue
            step += 1
        uploader.flush()
        commit_written_checkpoint(wait=True)
    finally:
        if profiler_active:
            jax.profiler.stop_trace()
        uploader.close()
        data_loader.close()
        if coordinator is not None:
            coordinator.close()
    logging.info(
        "Latent producer %s finished after %d bundles on plan host %d.", args.producer_id, num_bundles, plan_host_index
    )


if __name__ == "__main__":
    _logging.init_logging()
    main(tyro.cli(Args))
