"""Measure the peak per-chip HBM of a joint video-value config's train step on DUMMY data.

Peak HBM is determined by tensor SHAPES, not values, so a fake batch of the exact
shapes the real data loader would emit compiles to the identical XLA program as real
data. This maps a config's memory envelope (batch size, FSDP degree, dtype, frame
count) with no dataset, no VAE/text-embedding download, and no checkpoint -- only the
pretrained backbone metadata the model reads for its own shapes.

Fidelity comes from REUSING the real training entry points (never re-implementing them):
  * `optimist.training.init_state.init_train_state` builds and shards the critic train
    state (weights + optimizer state) exactly as training does.
  * `scripts/train_value_function.value_function_train_step` is the step measured,
    jitted exactly as the trainer's critic-only branch jits it (including the trainable-gradient
    sharding constraint that gradient accumulation relies on).
  * `optimist.training.sharding.initialize_mesh` performs JAX init + mesh construction and
    gates `jax.distributed.initialize()` on `config.tpu_run` (multi-host == TPU pods).

A config that trains from a latent queue (`external_video_latents=True`) is probed with the
batch the trainer receives from the queue: pre-encoded latents in place of pixel clips. The
weight loader is replaced by a no-op, because weights do not change a program's memory and a
restore of a large warm start would only cost time.

Per-chip memory is read two ways (`_read_peak_hbm`):
  * runtime `Device.memory_stats()["peak_bytes_in_use"]` against `bytes_limit` -- the authoritative peak,
    available only on GPU/TPU (`None` on CPU); this is the headline number. Every local device of every
    process is read and gathered, so the report names the device with the largest peak rather than assuming
    all chips are alike.
  * `Compiled.memory_analysis()` -- a backend-agnostic COMPILE-TIME size breakdown
    (argument/temp/output bytes) usable even on CPU, reported as a labeled estimate.

After the first executed step, `--timed-steps` more steps are timed (each started behind a global barrier),
giving the seconds per step of the probed program.

Only the joint video-value configs are supported: the dummy-batch builder is
specialized to their video/text/action input contract (`inputs_spec`).

Usage:
    uv run scripts/probe_peak_hbm.py --config-name <config_name> [--tpu-run] [--fsdp-devices N] [--batch-size N]
        [--gradient-accumulation-steps N] [--attention {dot_product,splash}] [--frames N] [--no-run]
        [--timed-steps N] [--seed N]

`--tpu-run` is required on a multi-host TPU slice and must run on every host of it.

Serving mode (`--serve`) instead asks whether a SERVE TWIN fits its host: the model, the training Gemma prompt
encoder and the worst request a client can send. It builds the policy through `scripts/serve_policy.py`'s own
`create_policy` (with `--interactive-candidates` and the inference mesh flags the server takes) and wraps it in the
`InteractiveMotPolicy` the server serves, so the encoder and its warm-up are counted. Memory is read after each phase
(backend up, model loaded, encoder built, policy ready, request served), then ONE "generate" request is sent: a zero
composite of the served size with the history frames the model reads, a valid episode prompt, a prompt schedule that
fills every prompt slot, `--num-candidates` candidates, and the generated futures decoded. The run fails (exit
status 1) unless every device's peak plus `--headroom-gib` is within that device's own limit.

    uv run scripts/probe_peak_hbm.py --config-name <serve twin> --serve --checkpoint-dir <merged step directory>
        --num-candidates N --tensor-devices T [--fsdp-devices F] [--headroom-gib 2]

Run it with the environment of the real server (for one host of a pod: `JAX_PLATFORMS=tpu TPU_VISIBLE_CHIPS=...
TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_PROCESS_BOUNDS=1,1,1`, no `TPU_PROCESS_ADDRESSES`); it is one process.
"""

from __future__ import annotations

import bisect
from collections.abc import Collection, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import importlib.util
import inspect
import logging
import pathlib
import sys
import time
import types
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import jax
from jax.experimental import multihost_utils
import numpy as np
import tyro

import optimist.policies.yam_policy as _yam_policy
import optimist.serving.process_exit as _process_exit
from optimist.training.config.delta import override
import optimist.training.sharding as sharding
import optimist.training.weight_loaders as _weight_loaders
import optimist.value_functions.base_value_functions as _value_fn
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
import optimist_core.array_typing as at
import optimist_core.prompt_text as _prompt_text
import optimist_core.text_embedding_lookup as _text_embedding_lookup
import optimist_data.host_coordination as _host_coordination

if TYPE_CHECKING:
    import optimist.training.config as _config

logger = logging.getLogger(__name__)

_BYTES_PER_GIB = 1024**3

# The raw clips that a latent-queue bundle replaces with latents.
_PIXEL_VIDEO_KEYS = ("observation_video", "prediction_video")

_TRAINING_PROBE_UNSUPPORTED_REMEDY = (
    "Re-run on a GPU/TPU host, or pass --no-run for a backend-agnostic compile-time estimate."
)


def _import_sibling_script(module_name: str, file_name: str) -> types.ModuleType:
    """Import `scripts/<file_name>` as a module by file path.

    The probe measures entry points that live in sibling SCRIPTS (`value_function_train_step`, the server's
    `create_policy`), and loading by a `__file__`-relative path (not a hardcoded absolute path) works both
    under `uv run scripts/probe_peak_hbm.py` and under pytest. Registered in `sys.modules`
    under a probe-specific `module_name` so repeat calls reuse one module
    object and its `main()` never runs.
    """
    if module_name in sys.modules:
        return sys.modules[module_name]
    module_path = pathlib.Path(__file__).resolve().parent / file_name
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _import_train_value_function_module() -> types.ModuleType:
    return _import_sibling_script("train_value_function_for_probe", "train_value_function.py")


@dataclasses.dataclass(frozen=True)
class DeviceMemoryReport:
    """One device's runtime memory readout, in bytes.

    `in_use_bytes` is what is live on the device at the moment of the readout, which a serving probe reads beside
    the cumulative peak; the training probe leaves it None.
    """

    process_index: int
    device_id: int
    peak_bytes: int
    limit_bytes: int
    in_use_bytes: int | None = None

    @property
    def peak_fraction(self) -> float:
        return self.peak_bytes / self.limit_bytes


@dataclasses.dataclass(frozen=True)
class PeakHbmResult:
    """One probe's memory readout. Reaching here means compile (+ optional run) did not OOM.

    `runtime_*` come from the authoritative runtime `Device.memory_stats()` and are
    populated only when the step actually ran on a GPU/TPU: `runtime_peak_gib` is the largest peak over every
    device of every process and `runtime_limit_gib` that device's limit, while `device_reports` lists each
    device. `compile_*` are the backend-agnostic `memory_analysis()` size breakdown (an estimate, never summed
    into a single fabricated "peak"). `seconds_per_step` is the slowest process's mean time of the timed
    steps, or None when none were timed.
    """

    runtime_peak_gib: float | None
    runtime_limit_gib: float | None
    compile_argument_gib: float | None
    compile_temp_gib: float | None
    compile_output_gib: float | None
    device_reports: tuple[DeviceMemoryReport, ...] = ()
    seconds_per_step: float | None = None


def build_dummy_batch(
    model_config: _joint_config.JointVideoModelConfig,
    batch_size: int,
    data_sharding: jax.sharding.NamedSharding,
    *,
    include_value_loss_mask: bool = False,
    action_history_steps: int = 0,
) -> dict[str, jax.Array]:
    """Build a globally-sharded fake batch of the exact shapes real data emits.

    Shapes come entirely from `model_config` (no dataset needed):
      * video/text/action tensors: `model_config.inputs_spec(...)` -- the same dict the
        model declares; its video dims mirror the dataset's `ImageViewConfig`
        composite height/width/offsets that the config author matched. With
        `external_video_latents` the pixel clips are replaced by the latents a latent-queue
        bundle carries (`external_video_latents_spec`), as the trainer receives them.
      * the 8 scalars/vectors `Transition.from_batch` hard-reads.

    `include_value_loss_mask` adds the per-sample mask that data configs masking the value loss
    (truncated episodes, excluded datasets) emit. `action_history_steps` (the data config's) adds the past actions
    and their pad mask that a flow expert reading a clean action prefix is fed. The UMI state history comes with
    its pad mask. The masks are all-False: padding changes the values the model reads, not the shapes its program is
    compiled for.
    """
    process_count = jax.process_count()

    def make_global_array(
        per_sample_shape: tuple[int, ...], dtype: np.dtype, fill: float | np.ndarray = 0.0
    ) -> jax.Array:
        # Assemble the global [batch_size, *shape] array from each host's local slice,
        # exactly as the data loader does (data_loader.py). Single-host => full array.
        process_local_batch_size = batch_size // process_count
        process_local_array = np.full((process_local_batch_size, *per_sample_shape), fill, dtype=dtype)
        return jax.make_array_from_process_local_data(
            data_sharding, process_local_array, (batch_size, *per_sample_shape)
        )

    input_specs = model_config.inputs_spec(batch_size=batch_size)
    if model_config.external_video_latents:
        input_specs = {
            input_name: input_spec
            for input_name, input_spec in input_specs.items()
            if input_name not in _PIXEL_VIDEO_KEYS
        }
        input_specs.update(model_config.external_video_latents_spec(batch_size=batch_size))
    batch: dict[str, jax.Array] = {
        input_name: make_global_array(tuple(input_spec.shape[1:]), np.dtype(input_spec.dtype))
        for input_name, input_spec in input_specs.items()
    }

    # `Transition.from_batch` hard-reads `state`/`next_state`. The state is the unified state when the
    # model conditions on grippers and the model's proprio otherwise; with neither, a length-1 placeholder
    # satisfies the constructor without being fed to the model.
    state_dim = model_config.state_dim if model_config.state_dim is not None else 1
    # A unified state's orientation quaternions are the identity (w = 1) rather than all zeros, so the experts'
    # relative-pose features run on valid rotations as they do on real data.
    state_row = np.zeros((state_dim,), dtype=np.float32)
    if model_config.action_gripper_conditioning or model_config.video_gripper_conditioning:
        state_row[_joint_config.UNIFIED_STATE_LEFT_ORIENTATION_SLICE.stop - 1] = 1.0
        state_row[_joint_config.UNIFIED_STATE_RIGHT_ORIENTATION_SLICE.stop - 1] = 1.0
    batch["state"] = make_global_array((state_dim,), np.dtype(np.float32), fill=state_row)
    batch["next_state"] = make_global_array((state_dim,), np.dtype(np.float32), fill=state_row)
    if model_config.expert_history.state is not None:
        num_history_lags = len(model_config.expert_history.state.lag_seconds)
        batch["state_history"] = make_global_array((num_history_lags, state_dim), np.dtype(np.float32), fill=state_row)
        state_history_pad_key = model_config.expert_state_history_pad_key
        assert state_history_pad_key is not None, "UMI proprio always carries a state-history pad mask."
        batch[state_history_pad_key] = make_global_array((num_history_lags,), np.dtype(np.bool_))
    if action_history_steps:
        batch["action_history"] = make_global_array(
            (action_history_steps, model_config.action_dim), np.dtype(np.float32)
        )
        batch["action_history_is_pad"] = make_global_array((action_history_steps,), np.dtype(np.bool_))
    batch["next_actions"] = make_global_array(
        (model_config.action_horizon, model_config.action_dim), np.dtype(np.float32)
    )
    batch["reward"] = make_global_array((), np.dtype(np.float32))
    batch["mc_return"] = make_global_array((), np.dtype(np.float32))
    batch["termination"] = make_global_array((), np.dtype(np.bool_))
    batch["truncation"] = make_global_array((), np.dtype(np.bool_))

    # Optional per-frame / per-step pad masks + fps that the joint loss reduction
    # reads; the real LeRobot RL pipeline emits all three for these configs.
    batch["image_is_pad"] = make_global_array((model_config.pred_num_frames,), np.dtype(np.bool_))
    batch["action_is_pad"] = make_global_array((model_config.action_horizon,), np.dtype(np.bool_))
    batch["fps"] = make_global_array((), np.dtype(np.float32), fill=30.0)
    if include_value_loss_mask:
        batch["value_loss_mask"] = make_global_array((), np.dtype(np.bool_), fill=1.0)
    return batch


def _reframe_model_config(
    model_config: _joint_config.JointVideoModelConfig, num_frames: int
) -> _joint_config.JointVideoModelConfig:
    """Re-derive `pred_num_frames` + evenly-spaced `prediction_video_offsets` for a
    frame-count sweep, spanning the SAME time window as the config's current offsets.

    `dataclasses.replace` re-runs `__post_init__`, which fail-fasts on an invalid
    frame count for the VAE temporal grid.
    """
    if not model_config.prediction_video_offsets:
        raise ValueError(
            "--frames requires the config to already define prediction_video_offsets "
            "(the time window to re-sample); this config has none."
        )
    window_seconds = model_config.prediction_video_offsets[-1]
    offsets = tuple(round(window_seconds * (i + 1) / num_frames, 4) for i in range(num_frames))
    return dataclasses.replace(model_config, pred_num_frames=num_frames, prediction_video_offsets=offsets)


def _gather_device_reports(local_reports: list[DeviceMemoryReport]) -> tuple[DeviceMemoryReport, ...]:
    """Every process's device reports, on every process, ordered by process then local device.

    Each integer goes through the coordination service rather than `process_allgather`, which narrows
    64-bit values to 32 bits when JAX's x64 mode is off and byte counts exceed 32 bits.
    """
    if jax.process_count() == 1:
        return tuple(local_reports)
    local_counts = _host_coordination.allgather_int(len(local_reports), stage="probe local device count")
    if len(set(local_counts)) != 1:
        raise RuntimeError(f"Processes report different numbers of local devices: {local_counts}.")
    per_process_columns = {
        field: [
            _host_coordination.allgather_int(getattr(report, field), stage=f"probe {field} {local_index}")
            for local_index, report in enumerate(local_reports)
        ]
        for field in ("device_id", "peak_bytes", "limit_bytes")
    }
    return tuple(
        DeviceMemoryReport(
            process_index=process_index,
            device_id=per_process_columns["device_id"][local_index][process_index],
            peak_bytes=per_process_columns["peak_bytes"][local_index][process_index],
            limit_bytes=per_process_columns["limit_bytes"][local_index][process_index],
        )
        for process_index in range(jax.process_count())
        for local_index in range(len(local_reports))
    )


def _read_local_device_reports(*, with_bytes_in_use: bool, unsupported_remedy: str) -> list[DeviceMemoryReport]:
    """One report per local device from `Device.memory_stats()`, failing fast on a backend that reports none.

    `peak_bytes_in_use` is cumulative since process start, so it reflects everything the process has done up to
    now (init, compile, execution). `with_bytes_in_use` also reads the bytes live on the device at this moment.
    `unsupported_remedy` ends the error of a backend without runtime memory statistics (e.g. CPU).
    """
    reports = []
    for device in jax.local_devices():
        memory_stats = device.memory_stats()
        if memory_stats is None or "peak_bytes_in_use" not in memory_stats:
            raise RuntimeError(
                f"Runtime peak-HBM readout is unsupported on backend {device.platform!r} "
                f"(Device.memory_stats() returned {memory_stats!r}). {unsupported_remedy}"
            )
        if not memory_stats.get("bytes_limit"):
            raise RuntimeError(
                f"Device {device.id} reports no bytes_limit in Device.memory_stats() ({memory_stats!r}), "
                "so its peak cannot be put against its capacity."
            )
        in_use_bytes = None
        if with_bytes_in_use:
            if "bytes_in_use" not in memory_stats:
                raise RuntimeError(
                    f"Device {device.id} reports no bytes_in_use in Device.memory_stats() ({memory_stats!r})."
                )
            in_use_bytes = int(memory_stats["bytes_in_use"])
        reports.append(
            DeviceMemoryReport(
                process_index=jax.process_index(),
                device_id=device.id,
                peak_bytes=int(memory_stats["peak_bytes_in_use"]),
                limit_bytes=int(memory_stats["bytes_limit"]),
                in_use_bytes=in_use_bytes,
            )
        )
    return reports


def _read_peak_hbm(compiled_train_step, *, step_executed: bool) -> PeakHbmResult:
    """Read per-chip memory two ways; headline the runtime peak, label the estimate.

    Fail-fast: if the step actually RAN but a backend device reports no runtime peak or limit
    (`Device.memory_stats()` is `None`, e.g. CPU), raise -- a compile-only estimate
    must be requested explicitly with `--no-run`.
    """
    compile_argument_gib = compile_temp_gib = compile_output_gib = None
    memory_analysis = compiled_train_step.memory_analysis()
    if memory_analysis is not None:
        compile_argument_gib = memory_analysis.argument_size_in_bytes / _BYTES_PER_GIB
        compile_temp_gib = memory_analysis.temp_size_in_bytes / _BYTES_PER_GIB
        compile_output_gib = memory_analysis.output_size_in_bytes / _BYTES_PER_GIB

    runtime_peak_gib = runtime_limit_gib = None
    device_reports: tuple[DeviceMemoryReport, ...] = ()
    if step_executed:
        local_reports = _read_local_device_reports(
            with_bytes_in_use=False, unsupported_remedy=_TRAINING_PROBE_UNSUPPORTED_REMEDY
        )
        device_reports = _gather_device_reports(local_reports)
        busiest_device = max(device_reports, key=lambda report: report.peak_bytes)
        runtime_peak_gib = busiest_device.peak_bytes / _BYTES_PER_GIB
        runtime_limit_gib = busiest_device.limit_bytes / _BYTES_PER_GIB

    return PeakHbmResult(
        runtime_peak_gib=runtime_peak_gib,
        runtime_limit_gib=runtime_limit_gib,
        compile_argument_gib=compile_argument_gib,
        compile_temp_gib=compile_temp_gib,
        compile_output_gib=compile_output_gib,
        device_reports=device_reports,
    )


def _time_steps(run_step, state, *, timed_steps: int) -> float:
    """Mean seconds per step over `timed_steps` steps of `run_step(state) -> state`, maximized over processes.

    Each step starts behind a global barrier so the processes measure the same interval; the slowest
    process's mean is the step time a synchronous run sees.
    """
    durations = []
    for step_index in range(timed_steps):
        multihost_utils.sync_global_devices(f"probe timed step {step_index}")
        start = time.perf_counter()
        state = run_step(state)
        jax.block_until_ready(state)
        durations.append(time.perf_counter() - start)
    mean_microseconds = round(1e6 * sum(durations) / len(durations))
    return max(_host_coordination.allgather_int(mean_microseconds, stage="probe seconds per step")) / 1e6


def _masks_value_loss(config: _config.TrainConfig) -> bool:
    """Whether the data config emits a per-sample `value_loss_mask` (see `JointLeRobotDataConfig`)."""
    return bool(
        getattr(config.data, "mask_value_loss_on_truncation", False)
        or getattr(config.data, "value_loss_excluded_dataset_prefixes", ())
    )


def probe(
    config: _config.TrainConfig,
    *,
    run: bool = True,
    mesh: jax.sharding.Mesh | None = None,
    timed_steps: int = 3,
) -> PeakHbmResult:
    """Compile (and optionally run) the real value-function train step on a dummy batch.

    Raises `ValueError` for a PDD student under distillation. OOM
    surfaces as an exception at `.compile()`/execution (the intended tripwire). `run=False` compiles only. After the
    first executed step, `timed_steps` further steps are timed (0 disables timing).
    """
    if timed_steps < 0:
        raise ValueError(f"timed_steps must be non-negative, got {timed_steps}.")
    model_config = config.model
    if _pdd.distills(model_config.pdd):
        raise ValueError(
            f"probe_peak_hbm cannot probe {config.name!r}: it distills a PDD student, whose train step needs a frozen "
            "teacher that this probe never loads. Probe a config that trains through its ordinary loss."
        )
    import optimist.training.init_state as _init_state

    train_value_function = _import_train_value_function_module()
    if mesh is None:
        mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # init_train_state runs OUTSIDE set_mesh, matching training (train_value_function.py):
    # its jit already threads shardings, and on multi-host an orbax barrier would clash
    # with a context mesh's device ordering.
    init_result = _init_state.init_train_state(config, jax.random.key(config.seed), mesh, resume=False)
    critic_state = init_result.train_state
    critic_sharding = init_result.sharding

    batch = build_dummy_batch(
        model_config,
        config.batch_size,
        data_sharding,
        include_value_loss_mask=_masks_value_loss(config),
        action_history_steps=getattr(config.data, "action_history_steps", 0),
    )
    # Fail fast before the slow compile if the fake batch can't even build a Transition.
    _value_fn.Transition.from_batch(batch)

    lr_schedule = config.lr_schedule.create()
    critic_gradient_sharding = critic_sharding.params.filter(config.trainable_filter)

    # The trainer's own step, so the compiled program is byte-for-byte what real training compiles.
    def _train_step(state, train_batch, rng):
        return train_value_function.value_function_train_step(
            config, lr_schedule, state, train_batch, rng, gradient_sharding=critic_gradient_sharding
        )

    jit_train_step = jax.jit(
        _train_step,
        in_shardings=(critic_sharding, data_sharding, replicated_sharding),
        out_shardings=(critic_sharding, replicated_sharding),
        donate_argnums=(0,),
    )

    # The step compiles + runs INSIDE set_mesh so the model's activation sharding
    # constraints resolve against the active mesh, matching real training.
    step_executed = False
    seconds_per_step = None
    with sharding.set_mesh(mesh):
        # AOT `.lower()` eagerly builds an `args_info` pytree whose leaves are jax
        # `ArgInfo` placeholders and unflattens them back into the input `TrainState`
        # (a struct.dataclass that is both a pytree and `@at.typecheck`'d on its
        # constructor), which trips the type check on the non-array placeholders.
        # Disable runtime typechecking only around the lowering -- the same tracing-time
        # false positive `array_typing` already patches for dataclass-annotation checks.
        with at.disable_typechecking():
            compiled_train_step = jit_train_step.lower(critic_state, batch, jax.random.key(config.seed + 1)).compile()
        if run:
            updated_critic_state, _metrics = compiled_train_step(critic_state, batch, jax.random.key(config.seed + 1))
            jax.block_until_ready(updated_critic_state)
            step_executed = True
            if timed_steps > 0:
                # The step donates its state, so each call must be fed the previous call's output.
                seconds_per_step = _time_steps(
                    lambda state: compiled_train_step(state, batch, jax.random.key(config.seed + 1))[0],
                    updated_critic_state,
                    timed_steps=timed_steps,
                )
    return dataclasses.replace(
        _read_peak_hbm(compiled_train_step, step_executed=step_executed), seconds_per_step=seconds_per_step
    )


# =============================================================================
# Serving: the policy a serve twin builds, under the worst request a client can send
# =============================================================================

_SERVING_HEADROOM_GIB = 2.0

# The text of the worst-case request, in the house style the dataset-balanced video model and its experts trained on
# (`policies/prompt_style.py`: rule C for the episode prompt, rule A for the steps). The episode prompt takes slot 0,
# and the steps fill the slots behind it. Each step is distinct after prompt normalization.
_WORST_CASE_EPISODE_PROMPT = "Pick up the water bottle with the left arm and pass it to the right arm."
_WORST_CASE_STEP_PROMPTS = (
    "left arm: grasp bottle (water bottle)",
    "left arm: lift bottle (water bottle)",
    "left arm: carry bottle (water bottle)",
    "right arm: grasp bottle (water bottle)",
    "right arm: lift bottle (water bottle)",
)


def build_worst_case_prompt_schedule(
    latent_prompt_frame_offsets: Sequence[Sequence[float]],
    *,
    num_observation_latents: int,
    fps: float,
    episode_prompt: str,
    step_prompts: Sequence[str],
    skip_prompts: Collection[str],
) -> list[dict[str, Any]]:
    """A `prompt_schedule` whose windows give the prediction latents `len(step_prompts)` distinct steps and leave
    the observation latents (the history and the current frame) on the episode prompt.

    With the episode prompt in slot 0 that is `1 + len(step_prompts)` slots, every one read by a latent: the most
    a request can make the server pack, since a prompt that finds no free slot makes its latent read the previous
    latent's. Frame 0 is left uncovered on purpose, so the observation latents read the episode prompt, as the
    server's rule gives a latent without a usable frame. The prediction latents are split into consecutive groups,
    one step each, and the last window ends one frame past the last frame any latent reads.

    `latent_prompt_frame_offsets` are the model's (seconds, observation latents first), `fps` the rate the server
    rounds them to whole frames at, and `skip_prompts` the prompts it counts as none. The schedule is read back
    through the server's own `latent_prompts_from_schedule` and must give every latent the prompt meant for it.
    """
    num_steps = len(step_prompts)
    if num_steps < 1:
        raise ValueError("A worst-case schedule needs at least one step prompt.")
    normalized_prompts = {_prompt_text.normalize_prompt(prompt) for prompt in (episode_prompt, *step_prompts)}
    if len(normalized_prompts) != num_steps + 1:
        raise ValueError(
            f"The episode prompt and the {num_steps} steps must differ after prompt normalization: "
            f"{[episode_prompt, *step_prompts]}."
        )
    if skipped := [prompt for prompt in step_prompts if prompt in skip_prompts]:
        raise ValueError(f"The server skips {skipped}, so no latent would read them.")

    frames_per_latent = [
        _text_embedding_lookup.offsets_in_whole_frames(offsets, fps) for offsets in latent_prompt_frame_offsets
    ]
    first_frames = [min(frames) for frames in frames_per_latent]
    prediction_starts = sorted(set(first_frames[num_observation_latents:]))
    if len(prediction_starts) < num_steps:
        raise ValueError(
            f"{num_steps} steps need {num_steps} prediction latents that start on different frames; the model's "
            f"{len(latent_prompt_frame_offsets) - num_observation_latents} prediction latents start on "
            f"{len(prediction_starts)}."
        )
    window_starts = [prediction_starts[group * len(prediction_starts) // num_steps] for group in range(num_steps)]
    window_ends = [*window_starts[1:], max(max(frames) for frames in frames_per_latent) + 1]
    schedule = [
        {"start_s": start / fps, "end_s": end / fps, "prompt": prompt}
        for start, end, prompt in zip(window_starts, window_ends, step_prompts, strict=True)
    ]

    expected_prompts = [episode_prompt] * num_observation_latents + [
        step_prompts[bisect.bisect_right(window_starts, first_frame) - 1]
        for first_frame in first_frames[num_observation_latents:]
    ]
    read_prompts = _text_embedding_lookup.latent_prompts_from_schedule(
        _text_embedding_lookup.prompt_windows(schedule),
        episode_prompt,
        latent_prompt_frame_offsets,
        fps=fps,
        skip_prompts=skip_prompts,
    )
    if list(read_prompts) != expected_prompts:
        raise ValueError(
            f"The schedule {schedule} gives the latents the prompts {list(read_prompts)}, not the {expected_prompts} "
            "it was built for; the latents' frames do not split into the windows."
        )
    return schedule


def build_worst_case_observation(
    model_config: _joint_config.JointVideoModelConfig, *, latent_prompt_fps: float, skip_latent_prompts: Collection[str]
) -> dict[str, Any]:
    """The observation of a request that makes a served joint video model do its most work, as a YAM client sends it.

    It is a zero composite of the model's size and, behind it, the `obs_num_frames - 1` history composites the
    model's observation window holds (a request without them compiles a smaller program), a placeholder gripper pose,
    the state and action history the experts read when they read any, the episode prompt and a `prompt_schedule`
    that fills every prompt slot. Shapes, not values, set the memory, so zeros stand in for camera frames.
    """
    num_slots = model_config.num_latent_text_slots
    if num_slots is None or num_slots < 2:
        raise ValueError(
            f"The worst-case request needs a model that reads several prompts per request, got num_latent_text_slots="
            f"{num_slots}."
        )
    if num_slots - 1 > len(_WORST_CASE_STEP_PROMPTS):
        raise ValueError(
            f"The probe has {len(_WORST_CASE_STEP_PROMPTS)} step prompts, fewer than the {num_slots - 1} the model's "
            f"{num_slots} slots hold besides the episode prompt."
        )
    composite_shape = (model_config.pixel_height, model_config.pixel_width, 3)
    observation: dict[str, Any] = {_yam_policy.COMPOSITE_KEY: np.zeros(composite_shape, dtype=np.uint8)}
    num_history_frames = model_config.obs_num_frames - 1
    if num_history_frames > 0:
        observation[_yam_policy.HISTORY_COMPOSITE_KEY] = np.zeros(
            (num_history_frames, *composite_shape), dtype=np.uint8
        )
    observation["observation/state"] = _yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE.copy()
    observation["prompt"] = _WORST_CASE_EPISODE_PROMPT
    _yam_policy.add_placeholder_expert_history(observation, model_config)
    observation[_text_embedding_lookup.PROMPT_SCHEDULE_KEY] = build_worst_case_prompt_schedule(
        model_config.latent_prompt_frame_offsets,
        num_observation_latents=model_config.num_obs_latents,
        fps=latent_prompt_fps,
        episode_prompt=_WORST_CASE_EPISODE_PROMPT,
        step_prompts=_WORST_CASE_STEP_PROMPTS[: num_slots - 1],
        skip_prompts=skip_latent_prompts,
    )
    return observation


def check_prompt_echo(echo: Mapping[str, Any] | None, *, num_slots: int) -> None:
    """Require the reply's echo of what the server built to show every prompt slot filled and read.

    The echo (`ltx_prompt_tokens.EchoLatentPromptSlots`) is how the probe knows its request went through the server's
    own prompt path and was not cut down by it: a prompt that found no slot or no text rows left in the buffer is an
    `overflow_latents` entry, which reads another prompt than the one sent.
    """
    if echo is None:
        raise ValueError(
            "The reply carries no latent_prompt_echo, so the server did not build the prompts from the request's "
            "schedule and the probe did not exercise that path."
        )
    slot_prompts = list(echo["slot_prompts"])
    if len(slot_prompts) != num_slots or not all(slot_prompts):
        raise ValueError(f"All {num_slots} prompt slots must hold a prompt, got {slot_prompts}.")
    if echo["overflow_latents"]:
        raise ValueError(
            f"Latents {echo['overflow_latents']} found no slot or no text rows for their prompts, so they read "
            f"another prompt than the one sent: {echo['latent_prompts']}."
        )
    if set(echo["latent_slots"]) != set(range(num_slots)):
        raise ValueError(f"Every slot must be read by a latent, got the slots {echo['latent_slots']}.")


@dataclasses.dataclass(frozen=True)
class ServingPhase:
    """Every local device's memory, live and peak, after one phase of building and serving the policy."""

    name: str
    elapsed_seconds: float
    device_reports: tuple[DeviceMemoryReport, ...]

    def __post_init__(self) -> None:
        if not self.device_reports or any(report.in_use_bytes is None for report in self.device_reports):
            raise ValueError(f"Phase {self.name!r} needs a report with in_use_bytes for every device.")


_PHASE_HEADER = f"{'phase':<42} {'t (s)':>8} {'in use':>9} {'peak':>9}  (GiB on the fullest device)"


def _phase_row(phase: ServingPhase) -> str:
    fullest_in_use_bytes = max(report.in_use_bytes for report in phase.device_reports)
    fullest_peak_bytes = max(report.peak_bytes for report in phase.device_reports)
    return (
        f"{phase.name:<42} {phase.elapsed_seconds:>8.1f} {fullest_in_use_bytes / _BYTES_PER_GIB:>9.2f} "
        f"{fullest_peak_bytes / _BYTES_PER_GIB:>9.2f}"
    )


class ServingPhaseRecorder:
    """Reads every local device's memory at the end of each phase and logs the row at once.

    A failure in a later phase (the request running out of memory) then still leaves the earlier phases' numbers
    in the log.
    """

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.phases: list[ServingPhase] = []
        logger.info(_PHASE_HEADER)

    def record(self, name: str) -> None:
        device_reports = tuple(
            _read_local_device_reports(with_bytes_in_use=True, unsupported_remedy="Re-run on a GPU/TPU host.")
        )
        phase = ServingPhase(
            name=name, elapsed_seconds=time.perf_counter() - self._start, device_reports=device_reports
        )
        self.phases.append(phase)
        logger.info(_phase_row(phase))


@dataclasses.dataclass(frozen=True)
class ServingProbeResult:
    """The phases of one serving probe. The last one is read after the worst-case request, so its peaks are the run's.

    The probe fits when every device's peak plus `headroom_bytes` is within that device's own limit.
    """

    phases: tuple[ServingPhase, ...]
    headroom_bytes: int

    def __post_init__(self) -> None:
        if not self.phases:
            raise ValueError("A serving probe result needs at least one phase.")

    @property
    def final_reports(self) -> tuple[DeviceMemoryReport, ...]:
        return self.phases[-1].device_reports

    @property
    def over_budget(self) -> tuple[DeviceMemoryReport, ...]:
        return tuple(
            report for report in self.final_reports if report.peak_bytes + self.headroom_bytes > report.limit_bytes
        )

    @property
    def fits(self) -> bool:
        return not self.over_budget

    def peak_hbm(self) -> PeakHbmResult:
        """The fullest device's peak and limit, in the training probe's result type."""
        fullest_device = max(self.final_reports, key=lambda report: report.peak_bytes)
        return PeakHbmResult(
            runtime_peak_gib=fullest_device.peak_bytes / _BYTES_PER_GIB,
            runtime_limit_gib=fullest_device.limit_bytes / _BYTES_PER_GIB,
            compile_argument_gib=None,
            compile_temp_gib=None,
            compile_output_gib=None,
            device_reports=self.final_reports,
        )


def format_serving_report(result: ServingProbeResult) -> list[str]:
    """The per-phase table, every device's final peak against its limit, and the verdict."""
    headroom_gib = result.headroom_bytes / _BYTES_PER_GIB
    lines = [_PHASE_HEADER, *(_phase_row(phase) for phase in result.phases)]
    for report in result.final_reports:
        margin_bytes = report.limit_bytes - report.peak_bytes - result.headroom_bytes
        lines.append(
            f"device {report.device_id}: peak {report.peak_bytes / _BYTES_PER_GIB:.2f} GiB of "
            f"{report.limit_bytes / _BYTES_PER_GIB:.2f} GiB, margin past the {headroom_gib:.2f} GiB reserve "
            f"{margin_bytes / _BYTES_PER_GIB:+.2f} GiB"
        )
    headline = result.peak_hbm()
    lines.append(
        f"max peak_hbm_per_chip={headline.runtime_peak_gib:.2f} GiB / limit={headline.runtime_limit_gib:.2f} GiB "
        f"across {len(result.final_reports)} devices"
    )
    if result.fits:
        tightest = min(result.final_reports, key=lambda report: report.limit_bytes - report.peak_bytes)
        tightest_margin_bytes = tightest.limit_bytes - tightest.peak_bytes - result.headroom_bytes
        lines.append(
            f"FIT: every device's peak plus the {headroom_gib:.2f} GiB reserve is within its limit "
            f"(tightest: device {tightest.device_id}, {tightest_margin_bytes / _BYTES_PER_GIB:+.2f} GiB)."
        )
    else:
        excesses = ", ".join(
            f"device {report.device_id} by "
            f"{(report.peak_bytes + result.headroom_bytes - report.limit_bytes) / _BYTES_PER_GIB:.2f} GiB"
            for report in result.over_budget
        )
        lines.append(f"DOES NOT FIT: peak plus the {headroom_gib:.2f} GiB reserve exceeds the limit of {excesses}.")
    return lines


@contextlib.contextmanager
def _recording_prompt_encoder_build(
    policy_config_module: types.ModuleType, recorder: ServingPhaseRecorder
) -> Iterator[None]:
    """Read memory just before and just after `create_trained_policy` builds the prompt encoder.

    The policy loads the model and then builds the encoder (and runs its warm-up encode) inside one call, so the
    two readings are what split the cost of the weights from the cost of the encoder without a second code path.
    `prompt_token_encoder_for_serving` is a module global that `create_trained_policy` looks up at call time; the
    original is restored on the way out. A build that never reached it, or that reached it for a config with no
    encoder to build (it returns None), fails the probe, since the encoder is part of what it measures.
    """
    original = policy_config_module.prompt_token_encoder_for_serving
    num_builds = 0

    def build_and_record(*args: Any, **kwargs: Any) -> Any:
        nonlocal num_builds
        num_builds += 1
        recorder.record("model loaded, before the prompt encoder")
        encoder_step = original(*args, **kwargs)
        if encoder_step is None:
            raise RuntimeError(
                "The policy built no prompt encoder: the config's input transforms do not tokenize the request's "
                "prompts, so the probe's request would not exercise the encoder."
            )
        recorder.record("prompt encoder built and warmed up")
        return encoder_step

    policy_config_module.prompt_token_encoder_for_serving = build_and_record
    try:
        yield
    finally:
        policy_config_module.prompt_token_encoder_for_serving = original
    if num_builds != 1:
        raise RuntimeError(
            f"create_trained_policy built {num_builds} prompt encoders, expected one: this config's input transforms "
            "do not tokenize the request's prompts, so the probe's request would not exercise the encoder."
        )


def probe_serving(
    serve_policy_module: types.ModuleType,
    config_name: str,
    checkpoint_dir: str,
    *,
    num_candidates: int,
    inference_tensor_devices: int,
    inference_fsdp_devices: int,
    headroom_bytes: int,
    recorder: ServingPhaseRecorder,
) -> ServingProbeResult:
    """Build a serve twin's policy as `scripts/serve_policy.py` does, send one worst-case request, read the peaks.

    The policy comes from the server's own `create_policy` with `--interactive-candidates num_candidates` (which
    keeps the VAE decoder and the future generator the candidate futures need) and the inference mesh flags, wrapped
    in the `InteractiveMotPolicy` the server serves. The request is an interactive "generate" with `num_candidates`
    candidates and decoded futures (see `build_worst_case_observation`), which compiles and runs every stage of the
    served path. Sessions the server would retain keep only their observation latents on the device, so one request
    does not show growth across `--max-sessions` requests.

    Raises if the reply does not show the server built the prompts from the schedule (see `check_prompt_echo`), or
    if the process spans several hosts (the probe issues its request itself, on its own).
    """
    import optimist.policies.interactive_mot_policy as _interactive
    import optimist.policies.mot_policy as _mot_policy
    import optimist.policies.policy_config as _policy_config
    import optimist.training.config as _config_module

    if jax.process_count() != 1:
        raise RuntimeError(
            f"The serving probe is one process, but this run has {jax.process_count()}; confine JAX to one host "
            "(TPU_PROCESS_BOUNDS=1,1,1, TPU_VISIBLE_CHIPS, TPU_CHIPS_PER_PROCESS_BOUNDS) as the server does."
        )
    train_config = _config_module.get_config(config_name)
    model_config = train_config.model
    for data_field in ("online_text_encoder", "latent_prompt_fps"):
        if getattr(train_config.data, data_field, None) is None:
            raise ValueError(
                f"{config_name!r} has no data.{data_field}: it is not a serve twin whose server builds each latent's "
                "prompt from the request's schedule, which is the path this probe measures."
            )
    observation = build_worst_case_observation(
        model_config,
        latent_prompt_fps=train_config.data.latent_prompt_fps,
        skip_latent_prompts=train_config.data.skip_latent_prompts,
    )
    request = {
        **observation,
        _interactive.MODE_KEY: _interactive.GENERATE,
        "num_candidates": num_candidates,
        "decode_futures": True,
    }

    serve_args = serve_policy_module.Args(
        policy=serve_policy_module.Checkpoint(config=config_name, dir=checkpoint_dir),
        interactive_candidates=num_candidates,
        inference_fsdp_devices=inference_fsdp_devices,
        inference_tensor_devices=inference_tensor_devices,
    )
    serve_policy_module.validate_policy_arguments(serve_args)

    recorder.record("backend initialized")
    with _recording_prompt_encoder_build(_policy_config, recorder):
        policy = serve_policy_module.create_policy(serve_args)
    recorder.record("policy ready")
    if not isinstance(policy, _mot_policy.MotPolicy):
        raise TypeError(f"{config_name!r} built a {type(policy).__name__}, not a MotPolicy.")
    interactive_policy = _interactive.InteractiveMotPolicy(
        policy,
        num_candidates=serve_args.interactive_candidates,
        dump_dir=serve_args.dump_dir,
        max_sessions=serve_args.max_sessions,
        batch_observations=serve_args.batch_observations,
    )

    reply = interactive_policy.infer(request)
    recorder.record("worst-case request served")
    check_prompt_echo(
        reply.get(_text_embedding_lookup.LATENT_PROMPT_ECHO_KEY), num_slots=model_config.num_latent_text_slots
    )
    return ServingProbeResult(phases=tuple(recorder.phases), headroom_bytes=headroom_bytes)


# The training probe's flags that `--serve` does not take. `check_mode_flags` requires each to stay at the default
# that `main`'s signature gives it.
_TRAINING_ONLY_FLAGS = (
    "tpu_run",
    "batch_size",
    "gradient_accumulation_steps",
    "attention",
    "frames",
    "run",
    "timed_steps",
    "seed",
)
_REQUIRED_SERVING_FLAGS = ("checkpoint_dir", "num_candidates", "tensor_devices")


def _flag(name: str, *, turned_off: bool = False) -> str:
    """The command-line spelling of a flag as it was given: `--no-run` for a boolean flag that was turned off."""
    spelling = name.replace("_", "-")
    return f"--no-{spelling}" if turned_off else f"--{spelling}"


def check_mode_flags(
    *, serve: bool, training_flags: Mapping[str, object], serving_flags: Mapping[str, object | None]
) -> None:
    """Reject flags of the other mode, and a serving run that leaves out a flag its answer depends on.

    `training_flags` are the training probe's flags by name and value; they must stay at their defaults under
    `--serve`. `serving_flags` are the serving flags, each None when not given: they are accepted only under
    `--serve`, and the checkpoint, the candidate count and the tensor-parallel width have no default there, since
    each is a choice that sets the memory being measured.
    """
    if serve:
        main_parameters = inspect.signature(main).parameters
        changed = [name for name in _TRAINING_ONLY_FLAGS if training_flags[name] != main_parameters[name].default]
        if changed:
            changed_flags = ", ".join(_flag(name, turned_off=training_flags[name] is False) for name in changed)
            raise ValueError(f"{changed_flags} configure the training-step probe and do not apply with --serve.")
        if missing := [name for name in _REQUIRED_SERVING_FLAGS if serving_flags[name] is None]:
            raise ValueError(f"--serve needs {', '.join(_flag(name) for name in missing)}.")
        for name in ("num_candidates", "tensor_devices"):
            if serving_flags[name] < 1:
                raise ValueError(f"{_flag(name)} must be at least 1, got {serving_flags[name]}.")
        if serving_flags["headroom_gib"] is not None and serving_flags["headroom_gib"] < 0:
            raise ValueError(f"--headroom-gib must not be negative, got {serving_flags['headroom_gib']}.")
    elif given := [name for name, value in serving_flags.items() if value is not None]:
        raise ValueError(f"{', '.join(_flag(name) for name in given)} apply only with --serve.")


def _run_serving_probe(
    config_name: str,
    *,
    checkpoint_dir: str,
    num_candidates: int,
    tensor_devices: int,
    fsdp_devices: int | None,
    headroom_gib: float,
) -> NoReturn:
    """Run `probe_serving`, print its report and exit non-zero unless the twin fits (or the probe failed)."""
    serve_policy_module = _import_sibling_script("serve_policy_for_probe", "serve_policy.py")
    recorder = ServingPhaseRecorder()
    try:
        result = probe_serving(
            serve_policy_module,
            config_name,
            checkpoint_dir,
            num_candidates=num_candidates,
            inference_tensor_devices=tensor_devices,
            inference_fsdp_devices=1 if fsdp_devices is None else fsdp_devices,
            headroom_bytes=round(headroom_gib * _BYTES_PER_GIB),
            recorder=recorder,
        )
    except Exception:
        logger.exception("Serving probe failed after %d phases.", len(recorder.phases))
        _process_exit.exit_without_unwinding(1)
    for line in format_serving_report(result):
        logger.info(line)
    _process_exit.exit_without_unwinding(0 if result.fits else 1)


def main(
    config_name: str,
    *,
    tpu_run: bool = False,
    fsdp_devices: int | None = None,
    batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    attention: Literal["dot_product", "splash"] | None = None,
    frames: int | None = None,
    run: bool = True,
    timed_steps: int = 3,
    seed: int | None = None,
    serve: bool = False,
    checkpoint_dir: str | None = None,
    num_candidates: int | None = None,
    tensor_devices: int | None = None,
    headroom_gib: float | None = None,
) -> None:
    """Probe one config's peak HBM: its train step, or with `--serve` its serve twin's policy.

    See the module docstring for the method. The serving flags (`--checkpoint-dir`, `--num-candidates`,
    `--tensor-devices`, `--headroom-gib`) apply only with `--serve`, where `--fsdp-devices` is the inference mesh's
    FSDP axis (serve_policy's `--inference-fsdp-devices`) and `--tensor-devices` its tensor axis
    (`--inference-tensor-devices`).
    """
    # `force` because importing the training stack already installs a root WARNING handler, which would make
    # a plain `basicConfig` a no-op and hide the INFO report.
    logging.basicConfig(level=logging.INFO, format="[probe] %(message)s", force=True)
    check_mode_flags(
        serve=serve,
        training_flags={
            "tpu_run": tpu_run,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "attention": attention,
            "frames": frames,
            "run": run,
            "timed_steps": timed_steps,
            "seed": seed,
        },
        serving_flags={
            "checkpoint_dir": checkpoint_dir,
            "num_candidates": num_candidates,
            "tensor_devices": tensor_devices,
            "headroom_gib": headroom_gib,
        },
    )
    if serve:
        assert checkpoint_dir is not None
        assert num_candidates is not None
        assert tensor_devices is not None
        _run_serving_probe(
            config_name,
            checkpoint_dir=checkpoint_dir,
            num_candidates=num_candidates,
            tensor_devices=tensor_devices,
            fsdp_devices=fsdp_devices,
            headroom_gib=_SERVING_HEADROOM_GIB if headroom_gib is None else headroom_gib,
        )
    import optimist.training.config as _config_module

    config = _config_module.get_config(config_name)

    overrides: dict[str, object] = {"weight_loader": _weight_loaders.NoOpWeightLoader(), "tpu_run": tpu_run}
    if fsdp_devices is not None:
        overrides["fsdp_devices"] = fsdp_devices
    if batch_size is not None:
        overrides["batch_size"] = batch_size
    if gradient_accumulation_steps is not None:
        overrides["gradient_accumulation_steps"] = gradient_accumulation_steps
    if seed is not None:
        overrides["seed"] = seed
    if attention is not None:
        overrides["model.backbone.attention"] = attention
    config = override(config, name=config.name, **overrides)
    if frames is not None:
        config = dataclasses.replace(config, model=_reframe_model_config(config.model, frames))

    # `initialize_mesh` gates jax.distributed.initialize() on config.tpu_run (the single source of
    # truth for the multi-host decision) and must run before any other JAX backend use.
    mesh = sharding.initialize_mesh(
        tpu_run=config.tpu_run,
        slurm_run=config.slurm_run,
        checkpoint_base_dir=config.checkpoint_base_dir,
        num_fsdp_devices=config.fsdp_devices,
        num_tensor_devices=config.tensor_parallelism,
    )

    if jax.process_index() == 0:
        logger.info(
            "config=%s fsdp=%d batch=%d grad_accum=%d optimizer_state_dtype=%s frames=%d devices=%d hosts=%d run=%s",
            config_name,
            config.fsdp_devices,
            config.batch_size,
            config.gradient_accumulation_steps,
            config.optimizer_state_dtype,
            config.model.pred_num_frames,
            jax.device_count(),
            jax.process_count(),
            run,
        )

    peak_hbm_result = probe(config, run=run, mesh=mesh, timed_steps=timed_steps)

    if jax.process_index() == 0:
        if peak_hbm_result.runtime_peak_gib is not None:
            for report in peak_hbm_result.device_reports:
                logger.info(
                    "process %d device %d: peak=%.2f GiB limit=%.2f GiB fraction=%.3f",
                    report.process_index,
                    report.device_id,
                    report.peak_bytes / _BYTES_PER_GIB,
                    report.limit_bytes / _BYTES_PER_GIB,
                    report.peak_fraction,
                )
            logger.info(
                "FIT across %d devices. max peak_hbm_per_chip=%.2f GiB / limit=%.2f GiB, max peak/limit fraction=%.3f",
                len(peak_hbm_result.device_reports),
                peak_hbm_result.runtime_peak_gib,
                peak_hbm_result.runtime_limit_gib,
                max(report.peak_fraction for report in peak_hbm_result.device_reports),
            )
        if peak_hbm_result.seconds_per_step is not None:
            logger.info(
                "seconds_per_step=%.3f (mean of %d timed steps, slowest process)",
                peak_hbm_result.seconds_per_step,
                timed_steps,
            )
        if peak_hbm_result.compile_temp_gib is not None:
            logger.info(
                "compile-time size estimate: argument=%.2f temp=%.2f output=%.2f GiB",
                peak_hbm_result.compile_argument_gib,
                peak_hbm_result.compile_temp_gib,
                peak_hbm_result.compile_output_gib,
            )


if __name__ == "__main__":
    tyro.cli(main)
