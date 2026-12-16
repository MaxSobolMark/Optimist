import dataclasses
import logging
import os
import types

import pytest
import tyro

from optimist.serving import mirroring as _mirroring
from optimist.serving import pod_topology as _pod_topology
from optimist.training.config.configs import maxdiffusion_mot_config_available
import optimist.training.config.configs.ltx as _ltx

from . import serve_policy

_CHECKPOINT_FLAGS = ("--policy.config", "experts", "--policy.dir", "experts_dir")


def _parse(*flags: str) -> serve_policy.Args:
    """Parse `flags` beside the checkpoint every server is given."""
    return tyro.cli(serve_policy.Args, args=[*_CHECKPOINT_FLAGS, *flags])


# =============================================================================
# The served checkpoint
# =============================================================================


def test_a_checkpoint_serves_on_a_single_device_axis_unless_asked_to_shard():
    args = _parse()

    assert isinstance(args.policy, serve_policy.Checkpoint)
    assert args.inference_fsdp_devices == 1
    assert args.inference_tensor_devices == 1


def test_a_checkpoint_parses_inference_mesh_sizes_beside_a_future_generator():
    args = _parse(
        "--inference-fsdp-devices",
        "4",
        "--inference-tensor-devices",
        "2",
        "--policy.future-generator-config",
        "generator",
        "--policy.future-generator-dir",
        "generator_dir",
    )

    assert isinstance(args.policy, serve_policy.Checkpoint)
    assert args.inference_fsdp_devices == 4
    assert args.inference_tensor_devices == 2
    assert args.policy.future_generator_config == "generator"


_VALUE_FLAGS = (
    "--policy.value-config",
    "values",
    "--policy.value-dir",
    "values_dir",
)


def test_path_replacements_parse_old_new_prefix_pairs():
    args = _parse(
        "--policy.path-replacements",
        "/home/a=/scratch/b",
        "gs://bucket/x=/data/x",
    )

    assert serve_policy.parse_path_replacements(args.policy.path_replacements) == {
        "/home/a": "/scratch/b",
        "gs://bucket/x": "/data/x",
    }


@pytest.mark.parametrize("entry", ["/home/a", "=/scratch/b", "/home/a="])
def test_a_path_replacement_without_both_prefixes_is_refused(entry):
    with pytest.raises(ValueError, match="OLD=NEW"):
        serve_policy.Checkpoint(config="experts", dir="experts_dir", path_replacements=(entry,))


@dataclasses.dataclass(frozen=True)
class _Paths:
    root: str
    nested: tuple
    by_name: dict
    count: int = 3


def test_path_prefixes_are_replaced_through_nested_dataclasses_tuples_and_mappings():
    config = _Paths(
        root="/home/a/ckpt",
        nested=("gs://bucket/x/vae", "/elsewhere/home/a", _Paths(root="/home/a", nested=(), by_name={})),
        by_name={"text": "/home/a/text.npz"},
    )

    replaced = serve_policy.replace_path_prefixes(config, {"/home/a": "/scratch/b", "gs://bucket/x": "/data/x"})

    assert replaced == _Paths(
        root="/scratch/b/ckpt",
        nested=("/data/x/vae", "/elsewhere/home/a", _Paths(root="/scratch/b", nested=(), by_name={})),
        by_name={"text": "/scratch/b/text.npz"},
    )


def _history_segment(kind: str) -> dict:
    return {
        "kind": kind,
        "rows": [f"observation/{kind}_history"],
        "echo_key": f"observation/{kind}_history_echo",
        "is_pad_key": f"observation/{kind}_history_is_pad",
    }


def test_the_value_model_drops_the_history_segments_only_the_policy_reads():
    policy_metadata = {"expert_history_contract": {"segments": [_history_segment("action"), _history_segment("state")]}}
    value_metadata = {"expert_history_contract": {"segments": [_history_segment("action")]}}

    keys = serve_policy.action_only_request_keys(policy_metadata, value_metadata)

    assert keys == {"observation/state_history", "observation/state_history_echo", "observation/state_history_is_pad"}


def test_a_value_config_needs_its_checkpoint_directory():
    with pytest.raises(ValueError, match="value"):
        serve_policy.Checkpoint(config="experts", dir="experts_dir", value_config="values")


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ([], "--interactive-candidates"),
        (["--interactive-candidates", "4", "--inference-fsdp-devices", "2"], "no --inference-fsdp-devices"),
        (["--interactive-candidates", "4", "--mirror-role", "leader"], "no --mirror-role"),
    ],
)
def test_a_value_config_is_refused_where_the_server_cannot_score_with_it(flags, message):
    args = _parse(*flags, *_VALUE_FLAGS)

    with pytest.raises(ValueError, match=message):
        serve_policy.validate_policy_arguments(args)


def test_a_value_config_beside_interactive_candidates_is_accepted():
    args = _parse(
        "--interactive-candidates",
        "4",
        *_VALUE_FLAGS,
        "--policy.value-devices",
        "2",
    )

    serve_policy.validate_policy_arguments(args)
    assert args.policy.value_devices == 2


@pytest.fixture
def recorded_meshes(monkeypatch) -> list[tuple[list[str], int]]:
    """The (devices, tensor devices) of every serving mesh built over four fake devices, each mesh standing in as the
    1-based count of meshes built so far."""
    meshes = []

    def record_mesh(devices, num_tensor_devices):
        meshes.append((list(devices), num_tensor_devices))
        return len(meshes)

    monkeypatch.setattr(serve_policy.jax, "devices", lambda: ["d0", "d1", "d2", "d3"])
    monkeypatch.setattr(serve_policy._policy, "make_mesh_on_devices", record_mesh)
    return meshes


def test_a_value_config_splits_each_models_devices_into_tensor_parallel_groups(recorded_meshes):
    args = _parse(
        "--interactive-candidates",
        "4",
        "--inference-tensor-devices",
        "2",
        *_VALUE_FLAGS,
        "--policy.value-devices",
        "2",
    )
    serve_policy.validate_policy_arguments(args)

    assert serve_policy.policy_and_value_meshes(args) == (1, 2)
    assert recorded_meshes == [(["d0", "d1"], 2), (["d2", "d3"], 2)]


def test_a_value_model_that_shares_the_policys_trunk_takes_the_policys_mesh(monkeypatch):
    args = _parse(
        "--interactive-candidates",
        "4",
        "--inference-tensor-devices",
        "4",
        *_VALUE_FLAGS,
        "--policy.value-shares-policy-trunk",
    )
    serve_policy.validate_policy_arguments(args)
    inference_meshes = []
    monkeypatch.setattr(
        serve_policy._policy,
        "make_inference_mesh",
        lambda **sizes: inference_meshes.append(sizes) or "policy mesh",
    )

    assert serve_policy.policy_and_value_meshes(args) == ("policy mesh", "policy mesh")
    assert inference_meshes == [{"num_tensor_devices": 4}]


@pytest.mark.parametrize("value_devices", ["1", "3"])
def test_value_devices_that_leave_either_model_a_partial_tensor_group_are_refused(recorded_meshes, value_devices):
    args = _parse(
        "--interactive-candidates",
        "4",
        "--inference-tensor-devices",
        "2",
        *_VALUE_FLAGS,
        "--policy.value-devices",
        value_devices,
    )

    with pytest.raises(ValueError, match="groups of --inference-tensor-devices 2"):
        serve_policy.policy_and_value_meshes(args)
    assert recorded_meshes == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"value_shares_policy_trunk": True}, "shares the policy's trunk with a --policy.value-config"),
        (
            {
                "value_config": "values",
                "value_dir": "values_dir",
                "value_shares_policy_trunk": True,
                "value_devices": 1,
            },
            "takes no",
        ),
    ],
)
def test_sharing_the_policys_trunk_needs_a_value_model_and_no_devices_of_its_own(options, message):
    with pytest.raises(ValueError, match=message):
        serve_policy.Checkpoint(config="experts", dir="experts_dir", **options)


def test_a_policy_on_a_given_mesh_gets_its_tensor_split_from_the_mesh(monkeypatch):
    loader_kwargs = {}
    monkeypatch.setattr(serve_policy._config, "get_config", lambda name, **kwargs: name)
    monkeypatch.setattr(
        serve_policy._policy_config,
        "create_trained_policy",
        lambda train_config, checkpoint_dir, **kwargs: loader_kwargs.update(kwargs) or "policy",
    )
    args = _parse("--inference-tensor-devices", "2")

    assert serve_policy.create_policy(args, mesh="mesh") == "policy"
    assert loader_kwargs["mesh"] == "mesh"
    assert (loader_kwargs["inference_fsdp_devices"], loader_kwargs["inference_tensor_devices"]) == (1, 1)


@pytest.mark.parametrize(
    ("flags", "expected_fsdp_devices", "expected_tensor_devices"),
    [([], 1, 1), (["--inference-fsdp-devices", "4", "--inference-tensor-devices", "2"], 4, 2)],
)
def test_the_inference_mesh_sizes_reach_the_policy_loader(
    monkeypatch, flags, expected_fsdp_devices, expected_tensor_devices
):
    loader_kwargs = {}

    def record_loader(train_config, checkpoint_dir, **kwargs):
        loader_kwargs.update(kwargs)
        return "policy"

    monkeypatch.setattr(serve_policy._config, "get_config", lambda name, **kwargs: name)
    monkeypatch.setattr(serve_policy._policy_config, "create_trained_policy", record_loader)
    args = _parse(*flags)

    assert serve_policy.create_policy(args) == "policy"
    assert loader_kwargs["inference_fsdp_devices"] == expected_fsdp_devices
    assert loader_kwargs["inference_tensor_devices"] == expected_tensor_devices


requires_maxdiffusion = pytest.mark.skipif(
    not maxdiffusion_mot_config_available(), reason="requires the optional MaxDiffusion package"
)


def _registered_config(name: str):
    (config,) = [config for config in _ltx.CONFIGS if config.name == name]
    return config


def _pdd_twin():
    return _registered_config(_ltx.LTX25_OWN_MOTION_PDD_SERVE_NAME)


def _record_the_policy_loader(monkeypatch, config) -> dict:
    """Serve `config` under the name 'experts' with a loader that records what it is handed instead of loading."""
    received = {}

    def record_loader(train_config, checkpoint_dir, **kwargs):
        received.update(train_config=train_config, **kwargs)
        return "policy"

    monkeypatch.setattr(serve_policy._config, "get_config", lambda name, **kwargs: config)
    monkeypatch.setattr(serve_policy._policy_config, "create_trained_policy", record_loader)
    return received


@requires_maxdiffusion
def test_a_checkpoint_served_without_a_pass_count_keeps_its_configs_sampler_and_metadata(monkeypatch):
    twin = _pdd_twin()
    received = _record_the_policy_loader(monkeypatch, twin)

    assert serve_policy.create_policy(_parse()) == "policy"
    assert received["train_config"] is twin
    assert "video_sample_kwargs" not in received


@requires_maxdiffusion
@pytest.mark.parametrize("passes", [4, 8])
def test_the_video_pass_count_rebuilds_the_config_and_its_published_sampler(monkeypatch, passes):
    twin = _pdd_twin()
    received = _record_the_policy_loader(monkeypatch, twin)

    serve_policy.create_policy(_parse("--policy.video-num-steps", str(passes)))

    served = received["train_config"]
    assert served.model.backbone.validation_num_steps == passes
    assert served.policy_metadata["video_sampler"] == {"solver": "pdd", "passes": passes}
    assert dataclasses.replace(served, model=twin.model, policy_metadata=twin.policy_metadata) == twin


@requires_maxdiffusion
@pytest.mark.parametrize("passes", [2, 3, 16])
def test_a_video_pass_count_the_heads_were_not_trained_for_is_refused_before_anything_is_loaded(monkeypatch, passes):
    received = _record_the_policy_loader(monkeypatch, _pdd_twin())

    with pytest.raises(ValueError, match=r"not divisible|need blocks"):
        serve_policy.create_policy(_parse("--policy.video-num-steps", str(passes)))
    assert not received


@requires_maxdiffusion
def test_a_video_pass_count_is_refused_for_a_config_that_does_not_sample_with_the_pdd_solver(monkeypatch):
    guided_twin = _registered_config(_ltx.LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME)
    received = _record_the_policy_loader(monkeypatch, guided_twin)

    with pytest.raises(ValueError, match="does not sample video with the PDD solver"):
        serve_policy.create_policy(_parse("--policy.video-num-steps", "4"))
    assert not received


@requires_maxdiffusion
def test_a_video_pass_count_is_refused_for_a_pdd_config_that_publishes_no_video_sampler(monkeypatch):
    twin = _pdd_twin()
    metadata_without_sampler = {key: value for key, value in twin.policy_metadata.items() if key != "video_sampler"}
    twin_without_sampler = dataclasses.replace(twin, policy_metadata=metadata_without_sampler)
    received = _record_the_policy_loader(monkeypatch, twin_without_sampler)

    with pytest.raises(ValueError, match="publish its video_sampler"):
        serve_policy.create_policy(_parse("--policy.video-num-steps", "4"))
    assert not received


@pytest.mark.parametrize("passes", ["0", "-4"])
def test_a_checkpoint_refuses_a_video_pass_count_below_one(passes):
    with pytest.raises((ValueError, SystemExit)):
        _parse("--policy.video-num-steps", passes)


def test_a_video_pass_count_is_refused_beside_a_future_generator_that_replaces_the_sampler():
    generator_flags = [
        "--policy.future-generator-config",
        "generator",
        "--policy.future-generator-dir",
        "generator_dir",
    ]

    with pytest.raises((ValueError, SystemExit)):
        _parse(*generator_flags, "--policy.video-num-steps", "4")


# =============================================================================
# Mirroring flags
# =============================================================================


def test_two_process_mirroring_keeps_its_original_flags():
    leader = serve_policy.resolve_mirror_plan(
        _parse(
            "--mirror-role",
            "leader",
            "--mirror-address",
            "w5:9100",
            "--distributed-coordinator",
            "w4:9000",
        )
    )
    follower = serve_policy.resolve_mirror_plan(
        _parse(
            "--mirror-role",
            "follower",
            "--mirror-address",
            "w5:9100",
            "--distributed-coordinator",
            "w4:9000",
            "--distributed-process-id",
            "1",
        )
    )

    assert leader == _mirroring.MirrorPlan("leader", 2, 0, "w4:9000", None, ("w5:9100",))
    assert follower == _mirroring.MirrorPlan("follower", 2, 1, "w4:9000", "w5:9100", ())
    assert serve_policy.resolve_mirror_plan(_parse()) is None


@pytest.mark.parametrize("interactive", [False, True])
def test_mirror_and_server_classify_requests_for_the_installed_policy(monkeypatch, interactive):
    args = _parse(
        "--mirror-role",
        "leader",
        "--mirror-address",
        "w5:9100",
        "--distributed-coordinator",
        "w4:9000",
    )
    server_options = {}
    leader_options = {}
    if interactive:
        args = dataclasses.replace(args, interactive_candidates=2, record=True)
        monkeypatch.setattr(serve_policy._mot_policy, "MotPolicy", types.SimpleNamespace)
        monkeypatch.setattr(serve_policy._policy, "PolicyRecorder", lambda inner, path: object())
    monkeypatch.setattr(serve_policy.jax.distributed, "initialize", lambda **kwargs: None)
    monkeypatch.setattr(
        serve_policy, "create_policy", lambda args, mesh: types.SimpleNamespace(metadata={}, can_generate_future=True)
    )
    monkeypatch.setattr(serve_policy._mirroring, "connect_to_follower", lambda address: address)
    monkeypatch.setattr(
        serve_policy._mirroring,
        "MirrorLeaderPolicy",
        lambda policy, connections, follower_addresses, **options: leader_options.update(options) or policy,
    )
    monkeypatch.setattr(serve_policy.socket, "gethostbyname", lambda hostname: "127.0.0.1")
    monkeypatch.setattr(
        serve_policy.websocket_policy_server,
        "WebsocketPolicyServer",
        lambda **kwargs: server_options.update(kwargs) or types.SimpleNamespace(serve_forever=lambda: None),
    )

    serve_policy._serve(args)

    mode = serve_policy._interactive.MODE_KEY
    for options in (leader_options, server_options):
        classify = options["runs_on_devices"]
        assert classify({"prompt": "task"})
        if interactive:
            assert not classify({mode: "choose"})
            assert classify({mode: "futures"})
        else:
            with pytest.raises(ValueError, match="requires --interactive-candidates"):
                classify({mode: "choose"})
    if interactive:
        with pytest.raises(KeyError, match="expired"):
            leader_options["preflight"]({mode: "futures", "session_id": "stale"})


def test_four_process_mirroring_needs_three_follower_addresses():
    flags = [
        "--mirror-role",
        "leader",
        "--distributed-coordinator",
        "w4:9000",
        "--distributed-num-processes",
        "4",
    ]

    plan = serve_policy.resolve_mirror_plan(
        _parse(*flags, "--mirror-follower-addresses", "w5:9100", "w6:9100", "w7:9100")
    )

    assert plan.num_processes == 4
    assert plan.follower_addresses == ("w5:9100", "w6:9100", "w7:9100")
    with pytest.raises(ValueError, match="needs 3 follower addresses"):
        serve_policy.resolve_mirror_plan(_parse(*flags, "--mirror-follower-addresses", "w5:9100", "w6:9100"))
    with pytest.raises(ValueError, match="needs 3 follower addresses"):
        serve_policy.resolve_mirror_plan(_parse(*flags, "--mirror-address", "w5:9100"))


def test_follower_addresses_end_at_the_policy_flags_that_follow_them():
    args = tyro.cli(
        serve_policy.Args,
        args=[
            "--mirror-role",
            "leader",
            "--mirror-follower-addresses",
            "w5:9100",
            "w6:9100",
            "w7:9100",
            *_CHECKPOINT_FLAGS,
            "--distributed-coordinator",
            "w4:9000",
            "--distributed-num-processes",
            "4",
        ],
    )

    assert args.mirror_follower_addresses == ("w5:9100", "w6:9100", "w7:9100")
    assert args.policy == serve_policy.Checkpoint(config="experts", dir="experts_dir")
    assert serve_policy.resolve_mirror_plan(args).num_processes == 4


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--mirror-role", "leader", "--mirror-address", "w5:9100"], "--distributed-coordinator"),
        (["--mirror-address", "w5:9100"], "only apply with --mirror-role"),
        (["--distributed-num-processes", "3"], "only apply with --mirror-role"),
        (
            ["--mirror-role", "follower", "--distributed-coordinator", "w4:9000"],
            "needs --mirror-address",
        ),
        (
            [
                "--mirror-role",
                "follower",
                "--mirror-address",
                "w5:9100",
                "--distributed-coordinator",
                "w4:9000",
            ],
            "1 or more",
        ),
        (
            [
                "--mirror-role",
                "follower",
                "--mirror-address",
                "w5:9100",
                "--distributed-coordinator",
                "w4:9000",
                "--distributed-process-id",
                "2",
            ],
            r"must lie in \[0, 2\)",
        ),
        (
            [
                "--mirror-role",
                "leader",
                "--mirror-address",
                "w5:9100",
                "--mirror-follower-addresses",
                "w6:9100",
                "--distributed-coordinator",
                "w4:9000",
            ],
            "not both",
        ),
        (
            ["--mirror-role", "leader", "--mirror-address", "w5", "--distributed-coordinator", "w4:9000"],
            "host:port",
        ),
    ],
)
def test_inconsistent_mirroring_flags_are_rejected(flags, message):
    with pytest.raises(ValueError, match=message):
        serve_policy.resolve_mirror_plan(_parse(*flags))


# =============================================================================
# Worker-box preflight
# =============================================================================


def test_the_listing_reads_the_pod_shape_from_flags_without_touching_the_metadata():
    lines = serve_policy.list_worker_boxes(
        _parse("--list-worker-boxes", "--host-bounds", "2,2,2", "--this-worker", "4")
    )

    assert len(lines) == 18


def test_a_startup_failure_logs_the_traceback_and_exits_non_zero(monkeypatch, caplog):
    exits = []
    monkeypatch.setattr(os, "_exit", exits.append)

    def failing_create_policy(args, **kwargs):
        raise RuntimeError("load failed")

    monkeypatch.setattr(serve_policy, "create_policy", failing_create_policy)

    with caplog.at_level(logging.ERROR):
        serve_policy.main(_parse())

    assert exits == [1]
    assert any(record.exc_info and "load failed" in str(record.exc_info[1]) for record in caplog.records)


def test_listing_boxes_exits_before_any_distributed_initialization_or_model_load(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("the preflight must not initialize JAX distributed or load a policy")

    monkeypatch.setattr(serve_policy.jax.distributed, "initialize", forbidden)
    monkeypatch.setattr(serve_policy, "create_policy", forbidden)

    serve_policy.main(_parse("--list-worker-boxes", "--host-bounds", "2,2,2", "--this-worker", "4"))

    assert len(capsys.readouterr().out.splitlines()) == 18


def test_the_listing_reads_the_pod_shape_and_worker_from_the_tpu_metadata(monkeypatch):
    environment = _pod_topology.parse_tpu_env("TPU_HOST_BOUNDS: '2,2,2'\nTPU_WORKER_ID: '5'\nOTHER: 'x'\n")
    monkeypatch.setattr(_pod_topology, "fetch_tpu_env", lambda: environment)

    lines = serve_policy.list_worker_boxes(_parse("--list-worker-boxes"))

    assert len(lines) == 18
    assert all("w5" in line for line in lines[:6])
    assert not any("w5" in line for line in lines[6:])


def test_the_listing_demands_the_pod_shape_when_the_metadata_has_none(monkeypatch):
    monkeypatch.setattr(_pod_topology, "fetch_tpu_env", dict)

    with pytest.raises(ValueError, match="--host-bounds"):
        serve_policy.list_worker_boxes(_parse("--list-worker-boxes", "--this-worker", "0"))


def test_the_listing_takes_the_chips_per_host_from_the_metadata(monkeypatch):
    environment = _pod_topology.parse_tpu_env(
        "TPU_HOST_BOUNDS: '2,1,1'\nTPU_WORKER_ID: '0'\nTPU_CHIPS_PER_HOST_BOUNDS: '2,2,2'\n"
    )
    monkeypatch.setattr(_pod_topology, "fetch_tpu_env", lambda: environment)

    (line,) = serve_policy.list_worker_boxes(_parse("--list-worker-boxes"))

    assert "TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,2" in line
