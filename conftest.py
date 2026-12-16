import glob
import importlib.util
import os

import pynvml
import pytest


def _has_gpu() -> bool:
    try:
        pynvml.nvmlInit()
        pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return False
    return True


def _has_tpu_device() -> bool:
    """Return whether the host exposes a Cloud TPU accelerator device."""
    return bool(glob.glob("/dev/accel*"))


def _libtpu_installed() -> bool:
    return importlib.util.find_spec("libtpu") is not None


def _set_jax_platforms_for_test_host() -> None:
    """Pin JAX_PLATFORMS so tests don't stall probing absent TPU hardware.

    uv.lock pulls the ``libtpu`` PJRT plugin on Linux, so off-cloud the venv ships both the
    CUDA and TPU plugins. With JAX_PLATFORMS unset, JAX treats TPU as a backend candidate and
    libtpu probes the GCP metadata server (169.254.169.254), which is unroutable off-cloud and
    retries for ~70 minutes before falling back. Forcing the platform list ahead of any JAX
    init skips that probe entirely.
    """
    if "JAX_PLATFORMS" in os.environ:
        return

    has_gpu = _has_gpu()
    has_tpu = _has_tpu_device()

    if _libtpu_installed() and not has_tpu:
        os.environ["JAX_PLATFORMS"] = "cuda,cpu" if has_gpu else "cpu"
    elif not has_gpu and not has_tpu:
        os.environ["JAX_PLATFORMS"] = "cpu"


def pytest_configure(config: pytest.Config) -> None:
    del config
    _set_jax_platforms_for_test_host()
