import dataclasses
import pathlib
import re
import subprocess
import sys
import types

import pytest

from optimist.tpu import config as tpu_config
from optimist.tpu import local_profiles_example

from . import run_on_tpu

# The launcher tests run against the example lab, whatever `local_profiles.py` holds (as the TPU package's tests do).
tpu_config.load_profiles(local_profiles_example)


def _config(**overrides) -> run_on_tpu.TPUJobConfig:
    config = run_on_tpu.TPUJobConfig(
        tpu_type="v6e-8",
        command="python train.py",
        user="ada",
        working_dir="/nfs/shared/ada/batch_value_learning",
        shared_cache_root="/nfs/shared/ada/optimist_cache",
    )
    return dataclasses.replace(config, **overrides)


def test_resolve_remote_paths_accepts_user_storage_subdirectories() -> None:
    config = _config(
        working_dir="/nfs/shared/ada/project/../batch_value_learning",
        shared_cache_root="/nfs/shared/ada/cache/",
    )
    tpu_config = run_on_tpu.get_tpu_config("v6e-8", user="ada")

    validated = run_on_tpu._resolve_remote_paths(config, tpu_config)

    assert validated.working_dir == "/nfs/shared/ada/batch_value_learning"
    assert validated.shared_cache_root == "/nfs/shared/ada/cache"


def test_resolve_remote_paths_uses_selected_user_defaults() -> None:
    config = _config(working_dir=None, shared_cache_root=None)
    tpu_config = run_on_tpu.get_tpu_config("v6e-8", user="ada")

    resolved = run_on_tpu._resolve_remote_paths(config, tpu_config)

    assert resolved.working_dir == tpu_config.default_working_dir
    assert resolved.shared_cache_root == tpu_config.default_shared_cache_root


def test_resolve_remote_paths_uses_local_disk_defaults_without_nfs() -> None:
    config = _config(working_dir=None, shared_cache_root=None, tpu_profile="us-east1-v6e-spot")
    tpu_config = run_on_tpu.get_tpu_config("v6e-8", user="ada", profile=config.tpu_profile)

    resolved = run_on_tpu._resolve_remote_paths(config, tpu_config)

    assert not tpu_config.uses_nfs
    assert resolved.working_dir == tpu_config.default_working_dir
    assert resolved.shared_cache_root == tpu_config.default_shared_cache_root


def test_resolve_remote_paths_accepts_local_disk_overrides_in_remote_home() -> None:
    config = _config(
        working_dir="/home/ada/worktrees/batch_value_learning",
        shared_cache_root="/home/ada/cache/optimist",
        tpu_profile="us-east1-v6e-spot",
    )
    tpu_config = run_on_tpu.get_tpu_config("v6e-8", user="ada", profile=config.tpu_profile)

    resolved = run_on_tpu._resolve_remote_paths(config, tpu_config)

    assert resolved.working_dir == "/home/ada/worktrees/batch_value_learning"
    assert resolved.shared_cache_root == "/home/ada/cache/optimist"


@pytest.mark.parametrize(
    ("field_name", "path"),
    [
        ("working_dir", "relative/project"),
        ("working_dir", "/tmp/project"),
        ("working_dir", "/nfs/shared/bob/batch_value_learning"),
        ("shared_cache_root", "/nfs/shared/ada"),
        ("shared_cache_root", "/nfs/shared/ada/../../tmp/cache"),
    ],
)
def test_resolve_remote_paths_rejects_paths_outside_user_namespace(field_name, path) -> None:
    with pytest.raises(ValueError, match=field_name):
        run_on_tpu._resolve_remote_paths(
            _config(**{field_name: path}),
            run_on_tpu.get_tpu_config("v6e-8", user="ada"),
        )


@pytest.mark.parametrize("field_name", ["working_dir", "shared_cache_root"])
def test_resolve_remote_paths_rejects_local_disk_paths_outside_remote_home(field_name) -> None:
    other_field_name = "shared_cache_root" if field_name == "working_dir" else "working_dir"
    with pytest.raises(ValueError, match=field_name):
        run_on_tpu._resolve_remote_paths(
            _config(
                **{field_name: "/tmp/optimist", other_field_name: None},
                tpu_profile="us-east1-v6e-spot",
            ),
            run_on_tpu.get_tpu_config("v6e-8", user="ada", profile="us-east1-v6e-spot"),
        )


_FUSE_ALL_GATHER_FLAG_NAME = "--xla_tpu_enable_async_collective_fusion_fuse_all_gather"


def test_job_environment_on_nfs_keeps_the_jax_cache_on_the_shared_filesystem(monkeypatch) -> None:
    # The launcher forwards the launching shell's own LIBTPU_INIT_ARGS, so an ambient value would leak into the result.
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)

    assert run_on_tpu._job_environment(
        "/nfs/shared/ada/cache", tpu_family="v6e", uses_nfs=True, gcs_bucket="ada-us-central1"
    ) == {
        "OPTIMIST_DATA_HOME": "/nfs/shared/ada/cache/optimist_assets",
        "JAX_COMPILATION_CACHE_DIR": "/nfs/shared/ada/cache/jax_compilation",
        "JAX_RAISE_PERSISTENT_CACHE_ERRORS": "true",
        "OPTIMIST_PRECOMPUTE_CACHE_DIR": "/nfs/shared/ada/cache/robocoin_precompute",
        "LIBTPU_INIT_ARGS": " ".join(run_on_tpu._TPU_LIBTPU_DEFAULT_FLAGS),
        "OPTIMIST_TPU_GCS_BUCKET": "ada-us-central1",
        "OPTIMIST_SHARD_ELIGIBILITY_PREFIX": "gs://ada-us-central1/shard_eligibility",
    }


def test_job_environment_without_nfs_shares_the_jax_cache_through_the_bucket(monkeypatch) -> None:
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)

    assert run_on_tpu._job_environment(
        "/home/ada/.cache/optimist_tpu",
        tpu_family="v6e",
        uses_nfs=False,
        gcs_bucket="ada-us-east1",
    ) == {
        "OPTIMIST_DATA_HOME": "/home/ada/.cache/optimist_tpu/optimist_assets",
        "JAX_COMPILATION_CACHE_DIR": "gs://ada-us-east1/jax_compilation_cache",
        "JAX_RAISE_PERSISTENT_CACHE_ERRORS": "true",
        "OPTIMIST_PRECOMPUTE_CACHE_DIR": "/home/ada/.cache/optimist_tpu/robocoin_precompute",
        "LIBTPU_INIT_ARGS": " ".join(run_on_tpu._TPU_LIBTPU_DEFAULT_FLAGS),
        "OPTIMIST_TPU_GCS_BUCKET": "ada-us-east1",
        "OPTIMIST_SHARD_ELIGIBILITY_PREFIX": "gs://ada-us-east1/shard_eligibility",
    }


def test_job_environment_jax_cache_is_shared_across_non_nfs_pods_that_share_a_bucket() -> None:
    def environment(cache_root: str, tpu_family: str, bucket: str) -> dict[str, str]:
        return run_on_tpu._job_environment(cache_root, tpu_family=tpu_family, uses_nfs=False, gcs_bucket=bucket)

    first_pod = environment("/home/ada/.cache/a", "v4", "bucket")
    second_pod = environment("/home/ada/.cache/b", "v6e", "bucket")
    other_bucket_pod = environment("/home/ada/.cache/a", "v4", "other")

    assert first_pod["JAX_COMPILATION_CACHE_DIR"] == second_pod["JAX_COMPILATION_CACHE_DIR"]
    assert first_pod["OPTIMIST_DATA_HOME"] != second_pod["OPTIMIST_DATA_HOME"]
    assert first_pod["JAX_COMPILATION_CACHE_DIR"] != other_bucket_pod["JAX_COMPILATION_CACHE_DIR"]


def test_job_environment_selects_libtpu_defaults_by_tpu_family(monkeypatch) -> None:
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)

    v4_environment = run_on_tpu._job_environment(
        "/home/bob/.cache/optimist_tpu", tpu_family="v4", uses_nfs=True, gcs_bucket="bucket"
    )
    v6e_environment = run_on_tpu._job_environment(
        "/home/bob/.cache/optimist_tpu", tpu_family="v6e", uses_nfs=True, gcs_bucket="bucket"
    )

    assert v4_environment["LIBTPU_INIT_ARGS"] == run_on_tpu._configure_tpu_libtpu_args("", tpu_family="v4")
    assert v6e_environment["LIBTPU_INIT_ARGS"] == run_on_tpu._configure_tpu_libtpu_args("", tpu_family="v6e")
    assert v4_environment["LIBTPU_INIT_ARGS"] != v6e_environment["LIBTPU_INIT_ARGS"]
    assert {name: value for name, value in v4_environment.items() if name != "LIBTPU_INIT_ARGS"} == {
        name: value for name, value in v6e_environment.items() if name != "LIBTPU_INIT_ARGS"
    }


def test_job_environment_forwards_the_launching_shells_libtpu_flag_over_the_v4_default(monkeypatch) -> None:
    user_flag = f"{_FUSE_ALL_GATHER_FLAG_NAME}=true"
    monkeypatch.setenv("LIBTPU_INIT_ARGS", user_flag)

    libtpu_init_args = run_on_tpu._job_environment(
        "/home/bob/.cache/optimist_tpu", tpu_family="v4", uses_nfs=True, gcs_bucket="bucket"
    )["LIBTPU_INIT_ARGS"].split()

    assert libtpu_init_args.count(user_flag) == 1
    assert f"{_FUSE_ALL_GATHER_FLAG_NAME}=false" not in libtpu_init_args


@pytest.mark.parametrize(
    ("explicit_arg", "default_arg"),
    [
        ("--xla_enable_async_all_gather=true", "--xla_enable_async_all_gather=true"),
        ("--xla_enable_async_all_gather=false", "--xla_enable_async_all_gather=true"),
        (
            "--noxla_tpu_overlap_compute_collective_tc",
            "--xla_tpu_overlap_compute_collective_tc=true",
        ),
    ],
)
def test_configure_tpu_libtpu_args_preserves_explicit_values(explicit_arg: str, default_arg: str) -> None:
    existing_args = f"--unrelated_flag=7 {explicit_arg}"

    effective_args = run_on_tpu._configure_tpu_libtpu_args(existing_args, tpu_family="v6e")

    assert effective_args.startswith(existing_args)
    assert effective_args.split().count(default_arg) == (1 if explicit_arg == default_arg else 0)


@pytest.mark.parametrize("tpu_family", ["v4", "v5e", "v6e"])
def test_configure_tpu_libtpu_args_adds_defaults_once(tpu_family: str) -> None:
    first_value = run_on_tpu._configure_tpu_libtpu_args("", tpu_family=tpu_family)

    assert set(run_on_tpu._tpu_libtpu_default_flags(tpu_family)) <= set(first_value.split())
    assert run_on_tpu._configure_tpu_libtpu_args(first_value, tpu_family=tpu_family) == first_value


def test_v4_libtpu_defaults_differ_from_the_other_families_only_in_all_gather_fusion() -> None:
    v4_flags = run_on_tpu._configure_tpu_libtpu_args("", tpu_family="v4").split()
    v6e_flags = run_on_tpu._configure_tpu_libtpu_args("", tpu_family="v6e").split()

    differing_flags = [(v4, v6e) for v4, v6e in zip(v4_flags, v6e_flags, strict=True) if v4 != v6e]
    assert differing_flags == [(f"{_FUSE_ALL_GATHER_FLAG_NAME}=false", f"{_FUSE_ALL_GATHER_FLAG_NAME}=true")]
    assert run_on_tpu._configure_tpu_libtpu_args("", tpu_family="v5e") == " ".join(v6e_flags)


@pytest.mark.parametrize("user_flag", [f"{_FUSE_ALL_GATHER_FLAG_NAME}=true", f"--no{_FUSE_ALL_GATHER_FLAG_NAME[2:]}"])
def test_user_libtpu_flag_wins_over_the_v4_default(user_flag: str) -> None:
    effective_args = run_on_tpu._configure_tpu_libtpu_args(f"--unrelated_flag=7 {user_flag}", tpu_family="v4")

    fusion_flags = [
        token
        for token in effective_args.split()
        if token.partition("=")[0] in (_FUSE_ALL_GATHER_FLAG_NAME, f"--no{_FUSE_ALL_GATHER_FLAG_NAME[2:]}")
    ]
    assert fusion_flags == [user_flag]


def test_family_libtpu_overrides_only_name_default_flags() -> None:
    default_flag_names = {flag.partition("=")[0] for flag in run_on_tpu._TPU_LIBTPU_DEFAULT_FLAGS}

    for value_overrides in run_on_tpu._TPU_LIBTPU_FLAG_VALUES_BY_FAMILY.values():
        assert set(value_overrides) <= default_flag_names


def test_configure_tpu_libtpu_args_rejects_invalid_shell_syntax() -> None:
    with pytest.raises(ValueError, match="Invalid LIBTPU_INIT_ARGS"):
        run_on_tpu._configure_tpu_libtpu_args("'", tpu_family="v6e")


def test_no_retry_allows_overwrite() -> None:
    run_on_tpu._validate_retry_command(
        "uv run scripts/train_value_function.py config --overwrite",
        retry_on_preemption=False,
    )


def test_retry_rejects_overwrite() -> None:
    with pytest.raises(ValueError, match="overwrite"):
        run_on_tpu._validate_retry_command(
            "uv run scripts/train_value_function.py config --overwrite",
            retry_on_preemption=True,
        )


def test_retry_requires_resume() -> None:
    with pytest.raises(ValueError, match="resume"):
        run_on_tpu._validate_retry_command(
            "uv run scripts/train_value_function.py config",
            retry_on_preemption=True,
        )


def test_retry_accepts_resume() -> None:
    run_on_tpu._validate_retry_command(
        "uv run scripts/train_value_function.py config --resume",
        retry_on_preemption=True,
    )


def test_retry_does_not_accept_resume_prefix() -> None:
    with pytest.raises(ValueError, match="resume"):
        run_on_tpu._validate_retry_command(
            "uv run scripts/train_value_function.py config --resume-from=100",
            retry_on_preemption=True,
        )


@pytest.mark.parametrize("tpu_name", ["v5e-ada-spot-64-west4a", "v5e-ada-256-0"])
def test_retry_rejects_pod_names_it_could_not_recreate(tpu_name) -> None:
    with pytest.raises(ValueError, match="cannot recreate"):
        run_on_tpu._validate_retry_pod_name(tpu_name, retry_on_preemption=True)


@pytest.mark.parametrize(
    ("tpu_name", "retry_on_preemption"),
    [("v5e-ada-spot-64-1", True), (None, True), ("v5e-ada-spot-64-west4a", False)],
)
def test_retry_accepts_recreatable_or_unnamed_pods(tpu_name, retry_on_preemption) -> None:
    run_on_tpu._validate_retry_pod_name(tpu_name, retry_on_preemption=retry_on_preemption)


def test_launcher_import_does_not_load_training_stack() -> None:
    # Each concurrent launcher is a long-lived local process, so the training stack must stay
    # out of its import graph.
    probe = (
        "import sys\n"
        "import scripts.run_on_tpu\n"
        "loaded = sorted(m for m in ('torch', 'jax', 'flax', 'cv2', 'av', 'pandas') if m in sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=pathlib.Path(__file__).resolve().parents[1])


def test_run_job_opens_the_nfs_compilation_cache_before_starting_the_job(monkeypatch) -> None:
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    nfs_deployment = run_on_tpu.get_tpu_config("v6e-8", user="ada")
    assert nfs_deployment.uses_nfs
    events: list[tuple[str, str]] = []

    class _Runner:
        local_session_name = "local"

        def __init__(self, name, *_args, **_kwargs):
            self.tpu_name = name

        def share_compilation_cache(self, cache_dir):
            events.append(("share", cache_dir))

        def start_job(self, _command, *, environment):
            events.append(("start", environment["JAX_COMPILATION_CACHE_DIR"]))

        def create_local_tmux_session(self):
            return False

        def monitor_job(self, *, poll_interval):
            return types.SimpleNamespace(state="completed", output_tail="", exit_code=0)

        def cleanup_local_tmux_session(self):
            return None

    class _Notifier:
        def __getattr__(self, _name):
            return lambda *_args, **_kwargs: None

    allocation = run_on_tpu.TPUAllocation("v6e-ada-8-0", nfs_deployment, created=True)
    monkeypatch.setattr(run_on_tpu, "find_or_create_tpu", lambda _config: allocation)
    monkeypatch.setattr(run_on_tpu, "_ensure_tpu_setup", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(run_on_tpu, "_prepare_remote_environment", lambda *_args: True)
    monkeypatch.setattr(run_on_tpu, "JobRunner", _Runner)
    monkeypatch.setattr(run_on_tpu, "SlackNotifier", _Notifier)

    assert run_on_tpu.run_job(_config()) == 0

    nfs_cache_dir = "/nfs/shared/ada/optimist_cache/jax_compilation"
    assert events == [("share", nfs_cache_dir), ("start", nfs_cache_dir)]


@pytest.mark.parametrize(
    ("venv_health", "force_install", "sync_code", "expected"),
    [
        # With code sync, a fresh working dir (no venv) installs whether or not --install-deps is set.
        ("absent", False, True, "install"),
        ("absent", True, True, "install"),
        # A missing interpreter is repaired, never reinstalled, with or without code sync.
        ("missing_interpreter", False, True, "repair_interpreter"),
        ("missing_interpreter", False, False, "repair_interpreter"),
        # Without code sync nothing is ever installed.
        ("absent", False, False, "refuse"),
        ("usable", False, False, "skip"),
        # An interpreter that exists but does not run is never deleted or rewritten, even when forced.
        ("broken", False, True, "refuse"),
        ("broken", True, True, "refuse"),
        # An existing, executable shared-NFS venv is left untouched unless --install-deps forces a sync.
        ("usable", False, True, "skip"),
        ("usable", True, True, "install"),
    ],
)
def test_decide_venv_action(venv_health, force_install, sync_code, expected) -> None:
    assert (
        run_on_tpu.decide_venv_action(venv_health=venv_health, force_install=force_install, sync_code=sync_code)
        == expected
    )


@pytest.mark.parametrize("has_netrc", [True, False])
def test_preparation_never_forwards_netrc(monkeypatch, tmp_path: pathlib.Path, *, has_netrc: bool) -> None:
    """Exercise the launcher's full per-host setup with only external processes replaced."""
    monkeypatch.setenv("HOME", str(tmp_path))
    if has_netrc:
        (tmp_path / ".netrc").write_text(
            "machine api.wandb.ai login user password fake-wandb-key\n"
            "machine unrelated.example login user password fake-unrelated-key\n"
        )

    calls: list[list[str]] = []

    def fake_run(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if "--dry-run" in args:
            worker = next(arg.removeprefix("--worker=") for arg in args if arg.startswith("--worker="))
            return subprocess.CompletedProcess(args, 0, f"ssh worker-{worker}\n", "")
        return subprocess.CompletedProcess(args, 0, "SKIP", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    config = _config(
        local_code_dir=str(tmp_path), working_dir=None, shared_cache_root=None, tpu_profile="us-east1-v6e-spot"
    )
    deployment = run_on_tpu.get_tpu_config(config.tpu_type, user=config.user, profile=config.tpu_profile)
    config = run_on_tpu._resolve_remote_paths(config, deployment)
    assert run_on_tpu._prepare_remote_environment(config, deployment, "test-pod", 2, types.SimpleNamespace())

    commands = [" ".join(args) for args in calls if args[0] == "gcloud"]
    assert all(".netrc" not in command for command in commands)
    assert all("fake-wandb-key" not in arg and "fake-unrelated-key" not in arg for args in calls for arg in args)
    assert any("--worker=all" in command and "enable-linger" in command for command in commands)
    assert any("--worker=all" in command and "uv sync" in command for command in commands)
    transfers = [args for args in calls if args[0] == "rsync"]
    assert sorted(args[-1] for args in transfers) == [f"worker-{i}:{config.working_dir}" for i in range(2)]
    assert all("--exclude=.netrc" in args for args in transfers)


def test_no_sync_code_on_a_fresh_shared_nfs_pod_repairs_the_venv_interpreter(monkeypatch) -> None:
    """A recreated pod has no pod-local interpreter; skipping the repair lets `uv run` rebuild the shared venv."""
    repaired_pods = []
    forbidden_calls = []

    monkeypatch.setattr(run_on_tpu, "_tpu_venv_health", lambda *_args, **_kwargs: "missing_interpreter")
    monkeypatch.setattr(
        run_on_tpu,
        "_repair_missing_venv_interpreter",
        lambda tpu_name, *_args, **_kwargs: repaired_pods.append(tpu_name),
    )
    # `_prepare_remote_environment` turns exceptions into a False return, so forbidden calls are recorded instead.
    for forbidden_name in ("sync_code", "install_deps"):
        monkeypatch.setattr(
            run_on_tpu, forbidden_name, lambda *_args, _name=forbidden_name, **_kwargs: forbidden_calls.append(_name)
        )
    monkeypatch.setattr(run_on_tpu, "keep_shared_memory_across_logouts", lambda *_args, **_kwargs: None)
    tpu_config = run_on_tpu.get_tpu_config("v5e-64", user="ada", profile="europe-v5e-spot")
    assert tpu_config.uses_nfs

    prepared = run_on_tpu._prepare_remote_environment(
        _config(tpu_type="v5e-64", sync_code=False),
        tpu_config,
        "v5e-ada-spot-64-2",
        run_on_tpu.get_worker_count("v5e-64"),
        run_on_tpu.SlackNotifier(),
    )

    assert prepared
    assert forbidden_calls == []
    assert repaired_pods == ["v5e-ada-spot-64-2"]


def test_a_failure_to_enable_lingering_is_reported_as_a_failed_preparation(monkeypatch) -> None:
    """A preempted pod fails the linger SSH; the launcher's preemption retry needs a False return, not an exception."""
    notified_errors = []

    def fail_to_enable_lingering(*_args, **_kwargs):
        raise subprocess.CalledProcessError(255, "ssh")

    monkeypatch.setattr(run_on_tpu, "keep_shared_memory_across_logouts", fail_to_enable_lingering)
    notifier = run_on_tpu.SlackNotifier()
    monkeypatch.setattr(notifier, "notify_error", lambda *args, **_kwargs: notified_errors.append(args))

    prepared = run_on_tpu._prepare_remote_environment(
        _config(tpu_type="v5e-64", sync_code=False),
        run_on_tpu.get_tpu_config("v5e-64", user="ada", profile="europe-v5e-spot"),
        "v5e-ada-spot-64-2",
        run_on_tpu.get_worker_count("v5e-64"),
        notifier,
    )

    assert not prepared
    assert len(notified_errors) == 1


def test_parse_venv_health_prefers_specific_states_and_reports_no_state() -> None:
    assert run_on_tpu.parse_venv_health("Warning: Permanently added\nmissing_interpreter\n") == "missing_interpreter"
    assert run_on_tpu.parse_venv_health("usable\n") == "usable"
    assert run_on_tpu.parse_venv_health("broken\n") == "broken"
    assert run_on_tpu.parse_venv_health("absent\n") == "absent"
    assert run_on_tpu.parse_venv_health("ssh: connection reset") is None


def test_parse_venv_python_version() -> None:
    cfg = "home = /home/u/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin\nversion_info = 3.12\nuv = 0.12.15\n"
    assert run_on_tpu.parse_venv_python_version(cfg) == "3.12"
    with pytest.raises(ValueError, match="version_info"):
        run_on_tpu.parse_venv_python_version("home = /x\n")


def test_parse_active_job_markers_skips_malformed_lines() -> None:
    listing = "v5e-ada-256-0\teurope-west4-b\nWarning: Permanently added host\n\nv5e-ada-spot-64-0\teurope-west4-a\n"
    assert run_on_tpu.parse_active_job_markers(listing) == {
        "v5e-ada-256-0": "europe-west4-b",
        "v5e-ada-spot-64-0": "europe-west4-a",
    }


def test_shared_venv_install_refused_while_another_pod_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live `job` session on another pod recorded in the registry blocks `uv sync`."""

    def fake_ssh(tpu_name, zone, command, *, project, worker="all", check=True, timeout=None, ssh_user=None):
        if ".tpu_active_jobs" in command:
            return subprocess.CompletedProcess([], 0, "v5e-ada-256-0\teurope-west4-b\nv5e-new\teurope-west4-a\n", "")
        assert "tmux has-session" in command
        assert tpu_name == "v5e-ada-256-0"
        return subprocess.CompletedProcess([], 0, "TPU_JOB_SESSION_RUNNING\n" * 4, "")

    monkeypatch.setattr(run_on_tpu, "ssh_command", fake_ssh)
    with pytest.raises(RuntimeError, match="v5e-ada-256-0 \\(europe-west4-b\\)"):
        run_on_tpu._assert_shared_venv_not_in_use(
            "v5e-new", "europe-west4-a", "proj", "/nfs/wd", ssh_user=None, force=False
        )
    run_on_tpu._assert_shared_venv_not_in_use("v5e-new", "europe-west4-a", "proj", "/nfs/wd", ssh_user=None, force=True)


def test_shared_venv_install_allowed_when_registered_pods_are_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    """A marker left behind by a preempted pod is unreachable and does not block the install."""

    def fake_ssh(tpu_name, zone, command, *, project, worker="all", check=True, timeout=None, ssh_user=None):
        if ".tpu_active_jobs" in command:
            return subprocess.CompletedProcess([], 0, "v5e-ada-spot-64-0\teurope-west4-a\n", "")
        return subprocess.CompletedProcess([], 1, "", 'This TPU has terminal state "PREEMPTED"')

    monkeypatch.setattr(run_on_tpu, "ssh_command", fake_ssh)
    run_on_tpu._assert_shared_venv_not_in_use(
        "v5e-new", "europe-west4-a", "proj", "/nfs/wd", ssh_user=None, force=False
    )


def test_install_deps_requires_sync_code() -> None:
    """--install-deps under --no-sync-code would silently no-op -> raise; either flag alone is valid."""
    with pytest.raises(ValueError, match="sync"):
        run_on_tpu.check_install_deps_requires_sync_code(install_deps=True, sync_code=False)
    run_on_tpu.check_install_deps_requires_sync_code(install_deps=True, sync_code=True)
    run_on_tpu.check_install_deps_requires_sync_code(install_deps=False, sync_code=False)


def test_adopt_and_restart_existing_are_rejected_together() -> None:
    """One attaches to the running job, the other kills it; there is no coherent
    combination, and picking either silently would be a guess at the user's intent."""
    with pytest.raises(ValueError, match="opposites"):
        run_on_tpu.check_adopt_flags_consistent(
            adopt=True, restart_existing=True, inspect_only=False, tpu_name="v6e-x-spot-8-0"
        )


def test_inspect_only_requires_a_named_pod() -> None:
    """Without a name the launcher would have to find or create a pod to answer, and
    provisioning a TPU is not an inspection."""
    with pytest.raises(ValueError, match="--inspect-only needs --tpu-name"):
        run_on_tpu.check_adopt_flags_consistent(adopt=False, restart_existing=False, inspect_only=True, tpu_name=None)


def test_adopt_requires_a_named_pod() -> None:
    """Unnamed, the launcher picks an IDLE pod -- which is by definition not running the
    job being adopted, so the flag could never do what it says."""
    with pytest.raises(ValueError, match="--adopt needs --tpu-name"):
        run_on_tpu.check_adopt_flags_consistent(adopt=True, restart_existing=False, inspect_only=False, tpu_name=None)


def test_consistent_adopt_flag_combinations_are_allowed() -> None:
    run_on_tpu.check_adopt_flags_consistent(adopt=False, restart_existing=False, inspect_only=False, tpu_name=None)
    run_on_tpu.check_adopt_flags_consistent(
        adopt=True, restart_existing=False, inspect_only=False, tpu_name="v6e-x-spot-8-0"
    )


def test_adopt_does_not_survive_a_pod_recreation() -> None:
    """--adopt describes the pod the launcher arrives at, not every lap of a retry.

    Because --adopt requires --tpu-name and a named pod is never reported as freshly
    created, the launcher's fresh-pod branch is reachable under --adopt ONLY after it
    recreated the pod itself. Carrying the flag into that lap made it refuse with
    "nothing to adopt" and exit -- leaving the spot pod it had just provisioned billing
    with no job on it, and the run it was told to supervise dead.
    """
    config = _config(
        tpu_type="v6e-32",
        command="uv run scripts/train_value_function.py cfg --resume",
        tpu_name="v6e-alice-spot-32-0",
        adopt=True,
        retry_on_preemption=True,
    )
    assert run_on_tpu.retry_lap_config(config).adopt is False


def test_the_retry_lap_changes_nothing_else() -> None:
    """Everything that identifies the run has to survive, or the retry restarts a
    different job than the one that was preempted."""
    config = _config(
        tpu_type="v6e-32",
        command="uv run scripts/train_value_function.py cfg --resume",
        tpu_name="v6e-alice-spot-32-0",
        adopt=True,
        retry_on_preemption=True,
    )
    assert dataclasses.replace(run_on_tpu.retry_lap_config(config), adopt=True) == config


def test_fresh_pod_rejects_a_pinned_name() -> None:
    with pytest.raises(ValueError, match="--fresh-pod"):
        run_on_tpu.check_fresh_pod_flags_consistent(
            fresh_pod=True, tpu_name="v6e-alice-spot-16-0", restart_existing=False
        )


def test_fresh_pod_rejects_restart_existing() -> None:
    """--restart-existing kills whatever job is running on the selected pod, but a
    --fresh-pod selection is always reported created=True, so run_job's fresh-pod
    branch skips the decision path --restart-existing acts through -- the combination
    would otherwise silently do nothing rather than restart anything."""
    with pytest.raises(ValueError, match="--restart-existing"):
        run_on_tpu.check_fresh_pod_flags_consistent(fresh_pod=True, tpu_name=None, restart_existing=True)


def test_fresh_pod_flag_combinations_that_are_consistent() -> None:
    run_on_tpu.check_fresh_pod_flags_consistent(fresh_pod=True, tpu_name=None, restart_existing=False)
    run_on_tpu.check_fresh_pod_flags_consistent(fresh_pod=False, tpu_name="v6e-alice-spot-16-0", restart_existing=False)
    run_on_tpu.check_fresh_pod_flags_consistent(fresh_pod=False, tpu_name=None, restart_existing=False)
    run_on_tpu.check_fresh_pod_flags_consistent(fresh_pod=False, tpu_name=None, restart_existing=True)


def test_fresh_pod_never_searches_for_an_idle_pod(monkeypatch) -> None:
    """The idle-pod probe is the adoption vector: it reports a sibling's mid-setup pod
    as free. Under --fresh-pod it must not run at all, and the pod must be reported as
    created so the launcher skips the running-job probe a brand-new pod cannot answer."""

    def _must_not_search(*args, **kwargs):
        raise AssertionError("find_available_tpu must not be called under --fresh-pod")

    monkeypatch.setattr(run_on_tpu, "find_available_tpu", _must_not_search)
    monkeypatch.setattr(run_on_tpu, "create_tpu", lambda tpu_type, **kwargs: "v6e-alice-spot-16-3")
    monkeypatch.setattr(run_on_tpu, "wait_for_tpu_ready", lambda *args, **kwargs: True)

    allocation = run_on_tpu.find_or_create_tpu(_config(tpu_type="v6e-16", command="uv run x", fresh_pod=True))
    assert allocation.name == "v6e-alice-spot-16-3"
    assert allocation.created is True


# =============================================================================
# Handing the launcher to the user's supervisor pod
# =============================================================================


def _with_supervisor(monkeypatch, supervisor_tpu: str | None) -> None:
    monkeypatch.setitem(
        tpu_config.TPU_USERS, "ada", dataclasses.replace(tpu_config.TPU_USERS["ada"], supervisor_tpu=supervisor_tpu)
    )


def test_a_launch_goes_to_the_users_supervisor_pod_unless_told_to_stay(monkeypatch) -> None:
    _with_supervisor(monkeypatch, "v5e-ada-64-0")
    assert run_on_tpu.supervisor_tpu_for(_config()) == "v5e-ada-64-0"
    assert run_on_tpu.supervisor_tpu_for(_config(supervise_from_here=True)) is None
    # Inspecting answers and exits; nothing has to outlive the terminal.
    assert run_on_tpu.supervisor_tpu_for(_config(inspect_only=True, tpu_name="v6e-ada-spot-8-0")) is None
    # `run_job` is what reports an unregistered user.
    assert run_on_tpu.supervisor_tpu_for(_config(user="nobody")) is None

    _with_supervisor(monkeypatch, None)
    assert run_on_tpu.supervisor_tpu_for(_config()) is None


def test_launcher_arguments_parse_back_to_the_config() -> None:
    config = _config(
        tpu_type="v5e-16",
        command="umask 000; A='x y' uv run scripts/train_value_function.py cfg --resume --name \"it's\"",
        tpu_name="v5e-ada-spot-16-3",
        tpu_profile="europe-v5e-spot",
        spot=True,
        sync_code=False,
        retry_on_preemption=True,
        allow_foreign_pod=True,
        supervise_from_here=True,
        local_code_dir="/nfs/shared/ada/batch_value_learning",
    )
    assert run_on_tpu.tyro.cli(run_on_tpu.TPUJobConfig, args=run_on_tpu.launcher_arguments(config)) == config

    minimal = _config(working_dir=None, shared_cache_root=None)
    assert run_on_tpu.tyro.cli(run_on_tpu.TPUJobConfig, args=run_on_tpu.launcher_arguments(minimal)) == minimal


def test_supervisor_start_command_is_valid_shell() -> None:
    command = run_on_tpu.supervisor_start_command(
        unit_name="tpu-launcher-v5e-ada-spot-16-3-20261124-120000-a1b2c3",
        working_dir="/nfs/shared/ada/batch_value_learning",
        fallback_python="/nfs/shared/ada/batch_value_learning/.venv/bin/python",
        arguments=["--command", "A='x y' python train.py --name \"it's\"", "--supervise-from-here"],
        log_path="/nfs/shared/ada/batch_value_learning/.tpu_launcher_logs/x.log",
    )
    subprocess.run(["bash", "-n", "-c", command], check=True)


@dataclasses.dataclass
class _HandOffCalls:
    synced: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    """(pod, remote dir) of each checkout sync."""
    ssh: list[tuple[str, str, str]] = dataclasses.field(default_factory=list)
    """(pod, worker, command) of each SSH command."""


def _stub_hand_off(monkeypatch, *, start_stdout: str) -> _HandOffCalls:
    calls = _HandOffCalls()
    monkeypatch.setattr(
        run_on_tpu,
        "sync_code",
        lambda local_dir, tpu_name, zone, remote_dir, *_args, **_kwargs: calls.synced.append((tpu_name, remote_dir)),
    )

    def fake_ssh(tpu_name, zone, command, **kwargs):
        calls.ssh.append((tpu_name, kwargs["worker"], command))
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=start_stdout, stderr="")

    monkeypatch.setattr(run_on_tpu, "ssh_command", fake_ssh)
    return calls


def test_hand_off_syncs_the_checkout_then_starts_the_launcher_on_the_supervisor(monkeypatch) -> None:
    _with_supervisor(monkeypatch, "v5e-ada-64-0")
    calls = _stub_hand_off(monkeypatch, start_stdout=f"banner\n{run_on_tpu._SUPERVISOR_RUNNING_MARKER}\n")
    config = _config(tpu_type="v5e-16", tpu_name="v5e-ada-spot-16-3", tpu_profile="europe-v5e-spot", working_dir=None)

    assert run_on_tpu.hand_off_to_supervisor(config, "v5e-ada-64-0") == 0

    working_dir = run_on_tpu.get_tpu_config("v5e-16", user="ada", profile="europe-v5e-spot").default_working_dir
    assert calls.synced == [("v5e-ada-64-0", working_dir)]
    ((tpu_name, worker, command),) = calls.ssh
    assert (tpu_name, worker) == ("v5e-ada-64-0", "0")
    # The launcher started there supervises from there, out of the synchronized working dir.
    assert "--supervise-from-here" in command
    assert f"--local-code-dir {working_dir}" in command


def test_an_adopting_hand_off_leaves_the_running_jobs_working_dir_alone(monkeypatch) -> None:
    _with_supervisor(monkeypatch, "v5e-ada-64-0")
    calls = _stub_hand_off(monkeypatch, start_stdout=run_on_tpu._SUPERVISOR_RUNNING_MARKER)
    config = _config(tpu_type="v5e-16", tpu_name="v5e-ada-spot-16-3", tpu_profile="europe-v5e-spot", adopt=True)

    assert run_on_tpu.hand_off_to_supervisor(config, "v5e-ada-64-0") == 0
    assert calls.synced == []
    ((_pod, _worker, command),) = calls.ssh
    assert "--adopt" in command


def test_hand_offs_started_in_the_same_second_get_their_own_units(monkeypatch) -> None:
    """A shared unit name would make the second launch report the first launch's launcher as its own."""
    _with_supervisor(monkeypatch, "v5e-ada-64-0")
    calls = _stub_hand_off(monkeypatch, start_stdout=run_on_tpu._SUPERVISOR_RUNNING_MARKER)

    class _FrozenDatetime(run_on_tpu.datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 30, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(
        run_on_tpu, "datetime", types.SimpleNamespace(datetime=_FrozenDatetime, UTC=run_on_tpu.datetime.UTC)
    )
    config = _config(tpu_type="v5e-16", tpu_profile="europe-v5e-spot", sync_code=False, fresh_pod=True)

    assert run_on_tpu.hand_off_to_supervisor(config, "v5e-ada-64-0") == 0
    assert run_on_tpu.hand_off_to_supervisor(config, "v5e-ada-64-0") == 0

    unit_names = {re.search(r"--unit=(\S+)", command).group(1) for _pod, _worker, command in calls.ssh}
    assert len(unit_names) == 2


def test_hand_off_fails_when_the_launcher_does_not_stay_up(monkeypatch) -> None:
    _with_supervisor(monkeypatch, "v5e-ada-64-0")
    _stub_hand_off(monkeypatch, start_stdout="Traceback (most recent call last): ...")
    config = _config(tpu_type="v5e-16", tpu_profile="europe-v5e-spot", sync_code=False)
    assert run_on_tpu.hand_off_to_supervisor(config, "v5e-ada-64-0") == 1


def test_hand_off_refuses_a_working_dir_the_supervisor_cannot_reach(monkeypatch) -> None:
    _with_supervisor(monkeypatch, "v5e-ada-64-0")
    calls = _stub_hand_off(monkeypatch, start_stdout=run_on_tpu._SUPERVISOR_RUNNING_MARKER)
    local_disk_profile = next(name for name, profile in tpu_config.TPU_PROFILES.items() if profile.nfs_server is None)
    family = tpu_config.TPU_PROFILES[local_disk_profile].family
    remote_home = tpu_config.TPU_USERS["ada"].remote_home
    config = _config(
        tpu_type=f"{family}-8",
        tpu_profile=local_disk_profile,
        working_dir=f"{remote_home}/batch_value_learning",
        shared_cache_root=f"{remote_home}/.cache/optimist_tpu",
    )

    assert run_on_tpu.hand_off_to_supervisor(config, "v5e-ada-64-0") == 2
    assert calls == _HandOffCalls()


def _prepare_shared_working_dir_from(monkeypatch, *, mounted_export: str | None) -> list[str]:
    """Prepare a v5e pod's shared working dir from a checkout at the same path, on a machine that mounts
    ``mounted_export`` at the deployment's mount path. Returns the code transports called."""
    code_transport_calls: list[str] = []
    monkeypatch.setattr(run_on_tpu, "sync_code", lambda *_args, **_kwargs: code_transport_calls.append("sync_code"))
    prepared_venvs: list[run_on_tpu.TPUJobConfig] = []
    monkeypatch.setattr(run_on_tpu, "_prepare_shared_venv", lambda config, *_args: prepared_venvs.append(config))
    monkeypatch.setattr(run_on_tpu, "keep_shared_memory_across_logouts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run_on_tpu, "_mounted_filesystem_source", lambda _mount_path: mounted_export)
    shared_nfs_config = run_on_tpu.get_tpu_config("v5e-64", user="ada", profile="europe-v5e-spot")
    config = _config(tpu_type="v5e-64", local_code_dir="/nfs/shared/ada/batch_value_learning/")

    assert run_on_tpu._prepare_remote_environment(
        config, shared_nfs_config, "v5e-ada-spot-64-0", 4, types.SimpleNamespace()
    )
    # Dependencies are handled as on any code-syncing launch.
    assert [prepared_config.sync_code for prepared_config in prepared_venvs] == [True]
    return code_transport_calls


def test_a_launcher_on_the_supervisor_does_not_sync_the_working_dir_onto_itself(monkeypatch) -> None:
    v5e_export = run_on_tpu.get_tpu_config("v5e-64", user="ada", profile="europe-v5e-spot").nfs_server
    assert _prepare_shared_working_dir_from(monkeypatch, mounted_export=v5e_export) == []


def test_a_checkout_at_the_working_dir_path_on_another_export_is_synced(monkeypatch) -> None:
    """Deployments mount different NFS exports at the same path, so an equal path is not the same directory."""
    assert _prepare_shared_working_dir_from(monkeypatch, mounted_export="10.0.0.1:/another_export") == ["sync_code"]
