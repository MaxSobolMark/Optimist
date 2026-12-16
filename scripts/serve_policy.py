import atexit
import dataclasses
import logging
import socket
from typing import Literal

import jax
import tyro

from optimist.policies import interactive_mot_policy as _interactive
from optimist.policies import mot_dump as _mot_dump
from optimist.policies import mot_policy as _mot_policy
from optimist.policies import policy as _policy
from optimist.policies import policy_config as _policy_config
from optimist.policies.policy_config import action_only_request_keys
from optimist.serving import mirroring as _mirroring
from optimist.serving import pod_topology as _pod_topology
from optimist.serving import process_exit as _process_exit
from optimist.serving import websocket_policy_server
from optimist.training import config as _config
from optimist.training.config.configs import serving as _serving
from optimist.training.config.configs.serving import parse_path_replacements
from optimist.training.config.configs.serving import replace_path_prefixes


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name.
    config: str
    # Checkpoint step directory (e.g., "checkpoints/<config>/<exp>/<step>").
    dir: str
    # Training config name of a separate full-depth joint video model that generates the futures an action
    # model with `expert_video_conditioning="dataset_t0"` conditions on. The action model still runs its
    # own backbone over the generated latents.
    future_generator_config: str | None = None
    # Checkpoint step directory of `future_generator_config`; required with it.
    future_generator_dir: str | None = None
    # Passes of the PDD sampler that generates the futures; None keeps the config's own count. A PDD sampler serves
    # every count its heads were trained for from one checkpoint, so this picks it at launch: the config is rebuilt with
    # it and its published `video_sampler` follows (`serving.with_pdd_video_passes`). Only a config that samples with
    # the PDD solver and publishes `video_sampler` takes it, and not beside a `future_generator_config`.
    video_num_steps: int | None = None
    # Training config name and checkpoint step directory of a value-only joint model whose value head scores every
    # interactive candidate's generated future (`interactive_mot_policy.ValuePolicyCandidateScorer`). The value model
    # reads the request's now/next prompt as its "Now: <step>." alone, the form the IQL value experts trained on. It is
    # placed in one of two ways:
    # * on the last `value_devices` visible devices (1 when unset; a multiple of `--inference-tensor-devices`) while
    #   the policy takes the others, each model whole on each group of `--inference-tensor-devices` of its devices;
    # * with `value_shares_policy_trunk`, on the policy's devices, taking the policy's arrays at every parameter path
    #   the two models share outside their experts, value head and VAE (which must hold the same frozen weights, as for
    #   experts trained on the policy's frozen trunk; the small ones are compared on load) and the policy's prompt
    #   encoder, so that the trunk and the text encoder are resident once (`policy_config.SharedWeights`).
    value_config: str | None = None
    value_dir: str | None = None
    value_devices: int | None = None
    value_shares_policy_trunk: bool = False
    # Path prefixes replaced in every loaded config before validation, each "OLD=NEW": where this host keeps local
    # copies of the assets a registered serve twin names on its own serve host.
    path_replacements: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.value_config is None) != (self.value_dir is None):
            raise ValueError("--policy.value-config and --policy.value-dir go together.")
        if self.value_devices is not None and self.value_devices < 1:
            raise ValueError(f"--policy.value-devices must be positive, got {self.value_devices}.")
        if self.value_shares_policy_trunk and self.value_config is None:
            raise ValueError(
                "--policy.value-shares-policy-trunk shares the policy's trunk with a --policy.value-config."
            )
        if self.value_shares_policy_trunk and self.value_devices is not None:
            raise ValueError(
                "--policy.value-shares-policy-trunk places the value model on the policy's devices: it takes no "
                "--policy.value-devices."
            )
        parse_path_replacements(self.path_replacements)
        if self.video_num_steps is not None and self.video_num_steps < 1:
            raise ValueError(f"--policy.video-num-steps must be positive, got {self.video_num_steps}.")
        if self.video_num_steps is not None and self.future_generator_config is not None:
            raise ValueError(
                "--policy.video-num-steps sets the passes of the served config's own PDD sampler, which a "
                "--policy.future-generator-config replaces."
            )


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # The trained checkpoint to serve.
    policy: Checkpoint

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Address to bind the server on. Use "127.0.0.1" to restrict exposure to SSH tunnels
    # (see docs/remote_inference.md, "Remote serving over SSH") rather than the whole network.
    host: str = "0.0.0.0"
    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # If provided, dump every request's MoT diagnostics (generated future latents, the current
    # post-transform composite frame, the sampled action chunk, and timing) to this
    # directory as one `request_<index>.npz` per call, plus `manifest.jsonl` (see
    # `optimist.policies.mot_dump.DumpingMotPolicy`). Requires the created policy to be a `MotPolicy`.
    dump_dir: str | None = None

    # If > 0, serve the human-in-the-loop protocol (`optimist.policies.interactive_mot_policy`): a
    # "generate" request returns this many decoded candidate futures with an action chunk each, and
    # a later "choose" request commits one. Requires a MotPolicy config; the checkpoint is loaded
    # with its VAE decoder so the candidates can be shown. `--dump-dir` then records every
    # candidate set plus the chosen one.
    interactive_candidates: int = 0
    # How many generated candidate sets stay retrievable ("choose"/"futures" by session id) before the
    # oldest is dropped; a client that fetches an episode's futures after the fact needs the whole
    # episode to still be there.
    max_sessions: int = 64
    # Observations per "generate_batch" round (automatic evaluation of many environments at once);
    # shorter requests are padded so every round compiles to one shape. One observation per chip of
    # the data-parallel mesh divides every stage evenly without padding the candidate count. None runs
    # each round at the size it arrives with.
    batch_observations: int | None = None
    # Serving-mesh axis sizes for a joint model too large to replicate on every device:
    # `inference_fsdp_devices` shards its weights FSDP-style (its config must then split each row's work over
    # those devices too, by context parallelism), and `inference_tensor_devices` splits them by attention heads
    # and FFN width (tensor parallelism, the faster layout for few rows).
    inference_fsdp_devices: int = 1
    inference_tensor_devices: int = 1

    # Multi-host serving (a TPU slice spanning several hosts): every jitted program must run on
    # every host, so one process ("leader") serves the websocket and forwards each request over a
    # TCP link to a "follower" process on the other host, which runs the identical policy call in
    # lockstep. Both processes load the same checkpoint from the same paths. `mirror_address` is
    # `host:port`: where the follower listens, and where the leader connects.
    # Only use on isolated, mutually trusted hosts. Mirror peers exchange unauthenticated pickle messages.
    mirror_role: Literal["none", "leader", "follower"] = "none"
    mirror_address: str | None = None
    # More than one follower: the leader's `host:port` list of every follower's `mirror_address`
    # (exactly `distributed_num_processes - 1` entries). With two processes `mirror_address` alone names
    # the one follower.
    mirror_follower_addresses: tuple[str, ...] = ()
    # JAX distributed coordination for the multi-host processes (checkpoint restore synchronizes
    # through it): the coordinator's `host:port` (on the leader), this process's index (0 for the
    # leader, 1.. for followers) and the process count (default two: leader and one follower).
    distributed_coordinator: str | None = None
    distributed_process_id: int = 0
    distributed_num_processes: int | None = None

    # Print the contiguous 2- and 4-host groups of this TPU pod that can form one multi-host serving group,
    # with the `TPU_PROCESS_BOUNDS` and task-id order each needs, then exit without loading anything.
    # The pod's host grid comes from the TPU metadata, or from `host_bounds` (`x,y,z`, e.g. "2,2,2" for a
    # v4-64) when the metadata is unreachable. Workers are laid out x-fastest unless `worker_coordinates`
    # (`worker=x,y,z` entries separated by ';') says otherwise. `this_worker` (default: the metadata's
    # worker id) is listed first. `verify_host_coordinate` additionally initializes JAX on this host (which
    # must be confined to it: TPU_PROCESS_BOUNDS=1,1,1) and checks its first chip's coordinate against the layout.
    list_worker_boxes: bool = False
    host_bounds: str | None = None
    this_worker: int | None = None
    worker_coordinates: str | None = None
    verify_host_coordinate: bool = False


def load_checkpoint_config(checkpoint: Checkpoint, config_name: str) -> _config.TrainConfig:
    """The registered config `config_name` with `checkpoint`'s path replacements applied before validation."""
    replacements = parse_path_replacements(checkpoint.path_replacements)
    return _config.get_config(
        config_name, transform_before_validation=lambda config: replace_path_prefixes(config, replacements)
    )


def policy_and_value_meshes(args: Args) -> tuple[jax.sharding.Mesh | None, jax.sharding.Mesh | None]:
    """The meshes of the policy and of a `--policy.value-config` value model beside it, or (None, None) without one.

    The value model takes the last `value_devices` visible devices and the policy the others, or, when it shares the
    policy's trunk, both take the mesh the policy would be served on alone (`policy.make_inference_mesh`). Within each
    mesh, groups of `--inference-tensor-devices` each hold the whole model, split by attention heads and FFN width, and
    the groups split the rows.
    """
    if args.policy.value_config is None:
        return None, None
    if args.policy.value_shares_policy_trunk:
        shared_mesh = _policy.make_inference_mesh(num_tensor_devices=args.inference_tensor_devices)
        return shared_mesh, shared_mesh
    devices = jax.devices()
    num_value_devices = 1 if args.policy.value_devices is None else args.policy.value_devices
    if num_value_devices >= len(devices):
        raise ValueError(
            f"--policy.value-devices {num_value_devices} leaves none of the {len(devices)} visible devices to the "
            "policy."
        )
    num_tensor_devices = args.inference_tensor_devices
    if num_value_devices % num_tensor_devices or (len(devices) - num_value_devices) % num_tensor_devices:
        raise ValueError(
            f"--policy.value-devices {num_value_devices} and the other {len(devices) - num_value_devices} visible "
            f"devices must each split into groups of --inference-tensor-devices {num_tensor_devices}."
        )
    return (
        _policy.make_mesh_on_devices(devices[:-num_value_devices], args.inference_tensor_devices),
        _policy.make_mesh_on_devices(devices[-num_value_devices:], args.inference_tensor_devices),
    )


def create_candidate_value_scorer(
    checkpoint: Checkpoint, value_mesh: jax.sharding.Mesh, policy: _mot_policy.MotPolicy
) -> _interactive.ValuePolicyCandidateScorer:
    """Load `checkpoint`'s value model on `value_mesh` as the scorer of `policy`'s interactive candidates, built over
    `policy`'s trunk and prompt encoder when `checkpoint.value_shares_policy_trunk` is set."""
    assert checkpoint.value_config is not None
    assert checkpoint.value_dir is not None
    shared_weights = None
    if checkpoint.value_shares_policy_trunk:
        shared_weights = _policy_config.shared_weights_of(policy, load_checkpoint_config(checkpoint, checkpoint.config))
    value_policy = _policy_config.create_trained_policy(
        load_checkpoint_config(checkpoint, checkpoint.value_config),
        checkpoint.value_dir,
        mesh=value_mesh,
        shared_weights=shared_weights,
    )
    if not isinstance(value_policy, _mot_policy.MotPolicy):
        raise ValueError(f"--policy.value-config must name a joint value model, got {type(value_policy).__name__}.")
    return _interactive.ValuePolicyCandidateScorer(
        value_policy,
        action_only_request_keys=action_only_request_keys(policy.metadata, value_policy.metadata),
    )


def create_policy(args: Args, *, mesh: jax.sharding.Mesh | None = None) -> _policy.Policy | _mot_policy.MotPolicy:
    """Create a policy from the given arguments, on `mesh` when given (a policy beside a value model)."""
    train_config = load_checkpoint_config(args.policy, args.policy.config)
    if args.policy.video_num_steps is not None:
        train_config = _serving.with_pdd_video_passes(train_config, args.policy.video_num_steps)
    future_generator_train_config = (
        None
        if args.policy.future_generator_config is None
        else load_checkpoint_config(args.policy, args.policy.future_generator_config)
    )
    if future_generator_train_config is not None or args.interactive_candidates > 0:
        # Candidate previews require decoded video frames. With a separate future generator they come
        # from the generator's own decoder, so the action model's VAE decoder would only take device
        # memory both models need.
        model_config = train_config.model
        train_config = dataclasses.replace(
            train_config,
            model=dataclasses.replace(
                model_config,
                backbone=dataclasses.replace(
                    model_config.backbone, vae_include_decoder=future_generator_train_config is None
                ),
            ),
        )
    return _policy_config.create_trained_policy(
        train_config,
        args.policy.dir,
        default_prompt=args.default_prompt,
        future_generator_config=future_generator_train_config,
        future_generator_checkpoint_dir=args.policy.future_generator_dir,
        enable_diagnostic_future_generation=args.interactive_candidates > 0,
        mesh=mesh,
        # A given mesh already carries the tensor split (`policy_and_value_meshes`).
        inference_fsdp_devices=args.inference_fsdp_devices if mesh is None else 1,
        inference_tensor_devices=args.inference_tensor_devices if mesh is None else 1,
    )


def resolve_mirror_plan(args: Args) -> _mirroring.MirrorPlan | None:
    """Check the mirroring flags and resolve them into this process's role; None when serving alone.

    With two processes the leader's `--mirror-address` names the one follower; with more, the leader lists its
    followers in `--mirror-follower-addresses`, exactly `distributed_num_processes - 1` of them.
    """
    if args.mirror_role == "none":
        stray_flags = [
            flag
            for flag, value in (
                ("--mirror-address", args.mirror_address),
                ("--mirror-follower-addresses", args.mirror_follower_addresses),
                ("--distributed-coordinator", args.distributed_coordinator),
                ("--distributed-num-processes", args.distributed_num_processes),
            )
            if value not in (None, ())
        ]
        if stray_flags:
            raise ValueError(f"{', '.join(stray_flags)} only apply with --mirror-role leader or follower.")
        return None
    if args.distributed_coordinator is None:
        raise ValueError("--distributed-coordinator must be given exactly when serving with a mirror role.")
    num_processes = 2 if args.distributed_num_processes is None else args.distributed_num_processes
    if num_processes < 2:
        raise ValueError(
            f"A mirrored group has at least two processes, got --distributed-num-processes {num_processes}."
        )
    if not 0 <= args.distributed_process_id < num_processes:
        raise ValueError(
            f"--distributed-process-id must lie in [0, {num_processes}), got {args.distributed_process_id}."
        )
    if args.mirror_role == "follower":
        if args.mirror_address is None:
            raise ValueError("--mirror-role follower needs --mirror-address, the address it listens on.")
        if args.mirror_follower_addresses:
            raise ValueError("--mirror-follower-addresses names the followers a leader connects to.")
        if args.distributed_process_id == 0:
            raise ValueError("A follower's --distributed-process-id is 1 or more; 0 is the leader.")
        _mirroring.parse_address(args.mirror_address)
        return _mirroring.MirrorPlan(
            role="follower",
            num_processes=num_processes,
            process_id=args.distributed_process_id,
            coordinator=args.distributed_coordinator,
            listen_address=args.mirror_address,
            follower_addresses=(),
        )
    if args.distributed_process_id != 0:
        raise ValueError("The leader's --distributed-process-id is 0.")
    if args.mirror_address is not None and args.mirror_follower_addresses:
        raise ValueError(
            "Give the followers as --mirror-address (one follower) or --mirror-follower-addresses, not both."
        )
    follower_addresses = args.mirror_follower_addresses or (
        () if args.mirror_address is None else (args.mirror_address,)
    )
    if len(follower_addresses) != num_processes - 1:
        raise ValueError(
            f"A leader of {num_processes} processes needs {num_processes - 1} follower addresses "
            f"(--mirror-address for one, otherwise --mirror-follower-addresses), got {len(follower_addresses)}."
        )
    for address in follower_addresses:
        _mirroring.parse_address(address)
    return _mirroring.MirrorPlan(
        role="leader",
        num_processes=num_processes,
        process_id=0,
        coordinator=args.distributed_coordinator,
        listen_address=None,
        follower_addresses=tuple(follower_addresses),
    )


def validate_policy_arguments(args: Args) -> None:
    """Reject flag combinations the chosen policy cannot honor, before anything loads."""
    if args.policy.value_config is not None:
        if args.interactive_candidates < 1:
            raise ValueError("--policy.value-config scores interactive candidates: it needs --interactive-candidates.")
        if args.inference_fsdp_devices != 1:
            raise ValueError(
                "--policy.value-config places the policy and the value model on meshes split at most by "
                "--inference-tensor-devices: it takes no --inference-fsdp-devices."
            )
        if args.mirror_role != "none":
            raise ValueError("--policy.value-config serves from one host: it takes no --mirror-role.")


# =============================================================================
# Pod topology: which hosts can form a multi-host serving group
# =============================================================================


def list_worker_boxes(args: Args) -> list[str]:
    """The preflight's output lines for `--list-worker-boxes`.

    The metadata key names (`TPU_HOST_BOUNDS`, `TPU_WORKER_ID`) and the x-fastest worker numbering are
    assumed to match libtpu's; `--verify-host-coordinate` checks this host's chip coordinate against the
    layout, and `--worker-coordinates` overrides the numbering outright.
    """
    environment = {} if args.host_bounds is not None and args.this_worker is not None else _pod_topology.fetch_tpu_env()
    if args.host_bounds is not None:
        host_bounds = _pod_topology.parse_bounds(args.host_bounds)
    else:
        if "TPU_HOST_BOUNDS" not in environment:
            raise ValueError("The TPU metadata has no TPU_HOST_BOUNDS; pass --host-bounds x,y,z.")
        host_bounds = _pod_topology.parse_bounds(environment["TPU_HOST_BOUNDS"])
    this_worker = args.this_worker
    if this_worker is None:
        if "TPU_WORKER_ID" not in environment:
            raise ValueError("The TPU metadata has no TPU_WORKER_ID; pass --this-worker.")
        this_worker = int(environment["TPU_WORKER_ID"])
    coordinates = (
        None if args.worker_coordinates is None else _pod_topology.parse_worker_coordinates(args.worker_coordinates)
    )
    boxes = _pod_topology.enumerate_worker_boxes(host_bounds, coordinates=coordinates)
    chips_per_host = (
        _pod_topology.parse_bounds(environment["TPU_CHIPS_PER_HOST_BOUNDS"])
        if "TPU_CHIPS_PER_HOST_BOUNDS" in environment
        else _pod_topology.CHIPS_PER_PROCESS_BOUNDS
    )
    lines = _pod_topology.format_worker_boxes(boxes, this_worker=this_worker, chips_per_process_bounds=chips_per_host)
    if args.verify_host_coordinate:
        lines.append(
            _pod_topology.verify_host_coordinate(
                coordinates or _pod_topology.worker_coordinates_x_fastest(host_bounds), this_worker, chips_per_host
            )
        )
    return lines


def main(args: Args) -> None:
    """Serve until interrupted; a failure before serving starts logs its traceback and exits non-zero.

    Exiting explicitly (rather than letting the exception unwind) is what releases the accelerators: after a
    failed load or warm-up the interpreter's own shutdown can wait indefinitely on runtime threads while the
    process still holds every TPU chip.
    """
    try:
        _serve(args)
    except Exception:
        _process_exit.arm_exit_watchdog()
        logging.exception("Server startup failed; exiting.")
        _process_exit.exit_without_unwinding()


def _serve(args: Args) -> None:
    if args.list_worker_boxes:
        print("\n".join(list_worker_boxes(args)))
        return
    validate_policy_arguments(args)
    mirror_plan = resolve_mirror_plan(args)
    if mirror_plan is not None:
        jax.distributed.initialize(
            coordinator_address=mirror_plan.coordinator,
            num_processes=mirror_plan.num_processes,
            process_id=mirror_plan.process_id,
        )
    listener = None
    if mirror_plan is not None and mirror_plan.role == "follower":
        assert mirror_plan.listen_address is not None
        # Listen before the (slow) model load so the leader can connect as soon as it is ready.
        listener = socket.create_server(_mirroring.parse_address(mirror_plan.listen_address), reuse_port=True)

    policy_mesh, value_mesh = policy_and_value_meshes(args)
    policy = create_policy(args, mesh=policy_mesh)
    policy_metadata = policy.metadata
    runs_on_devices = _interactive.noninteractive_runs_on_devices
    preflight = None

    if args.interactive_candidates > 0:
        if not isinstance(policy, _mot_policy.MotPolicy):
            raise ValueError(
                f"--interactive-candidates requires the created policy to be a MotPolicy (a joint video+action "
                f"model), got {type(policy).__name__}."
            )
        compute_candidate_values = None
        if value_mesh is not None:
            compute_candidate_values = create_candidate_value_scorer(args.policy, value_mesh, policy)
        policy = _interactive.InteractiveMotPolicy(
            policy,
            num_candidates=args.interactive_candidates,
            compute_candidate_values=compute_candidate_values,
            dump_dir=args.dump_dir,
            max_sessions=args.max_sessions,
            batch_observations=args.batch_observations,
        )
        policy_metadata = policy.metadata
        runs_on_devices = _interactive.runs_on_devices
        preflight = policy.preflight
    # Dump per-request MoT diagnostics, if requested. Must wrap the freshly created policy (before
    # any other wrapper below): the isinstance check and `DumpingMotPolicy` both need the real
    # `MotPolicy`, not something (e.g. `PolicyRecorder`) that merely proxies `infer`.
    elif args.dump_dir is not None:
        if not isinstance(policy, _mot_policy.MotPolicy):
            raise ValueError(
                f"--dump-dir requires the created policy to be a MotPolicy (a joint video+action "
                f"model), got {type(policy).__name__}."
            )
        policy = _mot_dump.DumpingMotPolicy(policy, args.dump_dir)
        # The writer thread is a daemon (never blocks process exit on its own); flush it on a
        # normal interpreter exit so a still-queued record from the last request or two isn't
        # silently dropped.
        atexit.register(policy.close)

    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    if listener is not None:
        _mirroring.run_mirror_follower(policy, listener)
        return
    if mirror_plan is not None:
        connections = [_mirroring.connect_to_follower(address) for address in mirror_plan.follower_addresses]
        policy = _mirroring.MirrorLeaderPolicy(
            policy, connections, mirror_plan.follower_addresses, runs_on_devices=runs_on_devices, preflight=preflight
        )
        logging.info("Mirroring device requests to followers %s", ", ".join(mirror_plan.follower_addresses))

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=policy_metadata,
        runs_on_devices=runs_on_devices,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
