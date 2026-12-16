"""Run the planner's local subtask checker alongside a single Optimist policy."""

import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

import huggingface_hub

_MODEL = "inkling-2-mini"
_REVISION = "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"
_PORT = 8856
# Inkling's reasoning parser and speculative decoder need a separate CUDA 13.2 PyTorch environment.
_WHEEL = (
    "https://wheels.vllm.ai/f89471b21e5f18efc4b79a8b25d14979a1b7cebe/"
    "vllm-0.34.1rc1.dev43%2Bgf89471b21-cp38-abi3-manylinux_2_28_x86_64.whl"
)


def _checker_command(model: str) -> list[str]:
    return [
        "uv",
        "tool",
        "run",
        "--python",
        "3.12",
        "--torch-backend",
        "cu132",
        "--with",
        "transformers==5.23.0",
        "--from",
        f"vllm @ {_WHEEL}",
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(_PORT),
        "--served-model-name",
        _MODEL,
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "4096",
        "--kv-cache-memory",
        str(6 << 30),
        "--gpu-memory-utilization",
        "0.3",
        "--max-num-seqs",
        "8",
        "--reasoning-parser",
        "inkling",
        "--limit-mm-per-prompt",
        '{"image":4}',
        "--speculative-config",
        '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
    ]


def _wait_ready(checker: subprocess.Popen) -> None:
    deadline = time.monotonic() + 1800
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        _check_running(checker, "Inkling")
        try:
            with local.open(f"http://127.0.0.1:{_PORT}/v1/models", timeout=2) as response:
                models = json.load(response)["data"]
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(1)
        else:
            if not any(entry["id"] == _MODEL for entry in models):
                raise RuntimeError(f"Unexpected model on port {_PORT}. Check the Inkling server log.")
            return
    raise TimeoutError("Timed out waiting for Inkling 2 Mini to load.")


def _check_running(process: subprocess.Popen, name: str) -> None:
    code = process.poll()
    if code is not None:
        raise RuntimeError(f"{name} exited with status {code}. See the server logs above.")


@contextlib.contextmanager
def _server(command: list[str], env: dict[str, str]):
    # uv and vLLM both spawn children. Stop only the process group created for this service.
    child = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        yield child
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=20)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def _terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def serve(command: list[str], *, cache_dir: Path, port: int) -> None:
    """Start the checker first so vLLM profiles memory before JAX allocates the policy arena."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip()
    if not gpu or "," in gpu or gpu == "-1":
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to one GPU for Optimist and Inkling, for example CUDA_VISIBLE_DEVICES=0."
        )
    for number in (_PORT, port):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", number))
            except OSError as error:
                raise RuntimeError(f"Cannot start local services on 127.0.0.1:{number}: {error}") from error

    print(f"Preparing Inkling 2 Mini on GPU {gpu}. Use --policy-only to omit the checker.", flush=True)
    model = huggingface_hub.snapshot_download(
        "thinkingmachines/Inkling-2-Mini", revision=_REVISION, cache_dir=str(cache_dir / "inkling")
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    checker_env = {
        **env,
        "HF_HUB_OFFLINE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "OMP_NUM_THREADS": "1",
        "VLLM_NO_USAGE_STATS": "1",
    }
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
        checker_env.pop(key, None)
    policy_env = {**env, "JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.65"}
    policy_env.pop("XLA_CLIENT_MEM_FRACTION", None)
    policy_env.setdefault("XLA_FLAGS", "--xla_disable_hlo_passes=dot-merger")
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        with _server(_checker_command(model), checker_env) as checker:
            _wait_ready(checker)
            print(f"Inkling ready on 127.0.0.1:{_PORT}. Starting Optimist on GPU {gpu}.", flush=True)
            with _server(command, policy_env) as policy:
                while True:
                    _check_running(checker, "Inkling")
                    _check_running(policy, "Optimist")
                    time.sleep(1)
    finally:
        signal.signal(signal.SIGTERM, previous)
