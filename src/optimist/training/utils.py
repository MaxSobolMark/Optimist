from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import functools
import json
import os
import socket
import time
from typing import Any
import urllib.parse
import urllib.request

from etils import epath
from flax import nnx
from flax import struct
import jax
import optax

from optimist_core import array_typing as at


def require_writable_compilation_cache() -> None:
    """Make persistent compilation cache errors raise, and fail now if the configured cache cannot be written.

    JAX only warns when a cache write fails, so an unwritable cache (for example an NFS directory another pod's user
    created) recompiles every program on every run without stopping it. With no cache directory configured there is
    nothing to check.
    """
    jax.config.update("jax_raise_persistent_cache_errors", val=True)
    cache_dir = jax.config.jax_compilation_cache_dir
    if not cache_dir:
        return
    directory = epath.Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / f".write_probe_{socket.gethostname()}_{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as error:
        raise PermissionError(
            f"The JAX compilation cache {cache_dir} is not writable by this user; make it writable (on an NFS TPU "
            "pod, run_on_tpu.py opens it to every user; a bucket cache needs write access to the bucket) or point "
            "JAX_COMPILATION_CACHE_DIR elsewhere."
        ) from error


@at.typecheck
@struct.dataclass
class TrainState:
    step: at.Int[at.ArrayLike, ""]
    params: nnx.State
    model_def: nnx.GraphDef[nnx.Module]
    opt_state: optax.OptState
    tx: optax.GradientTransformation | optax.GradientTransformationExtraArgs = struct.field(pytree_node=False)

    ema_decay: float | None = struct.field(pytree_node=False)
    ema_params: nnx.State | None = None


@at.typecheck
def tree_to_info(tree: at.PyTree, interp_func: Callable[[Any], str] = str) -> str:
    """Converts a PyTree into a human-readable string for logging. Optionally, `interp_func` can be provided to convert
    the leaf values to more meaningful strings.
    """
    tree, _ = jax.tree_util.tree_flatten_with_path(tree)
    return "\n".join(f"{jax.tree_util.keystr(path)}: {interp_func(value)}" for path, value in tree)


@at.typecheck
def array_tree_to_info(tree: at.PyTree) -> str:
    """Converts a PyTree of arrays into a human-readable string for logging."""
    return tree_to_info(tree, lambda x: f"{x.shape}@{x.dtype}")


def _read_text_from_url(url: str, *, headers: Mapping[str, str] | None = None, timeout_seconds: float = 2.0) -> str:
    """Fetch a URL and return the decoded response body."""
    request_headers = dict(headers) if headers is not None else {}
    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return response.read().decode("utf-8")
    except Exception as exc:
        raise ValueError(f"Failed request to {url}: {exc}") from exc


def _read_gce_metadata_value(path: str) -> str:
    """Query GCE metadata server."""
    metadata_url_base = "http://metadata.google.internal/computeMetadata/v1"
    metadata_headers = {"Metadata-Flavor": "Google"}
    normalized_path = path.lstrip("/")
    return _read_text_from_url(f"{metadata_url_base}/{normalized_path}", headers=metadata_headers)


@functools.lru_cache(maxsize=1)
def get_current_gcp_region() -> str:
    """Get current GCP region from metadata server zone."""
    zone_value = _read_gce_metadata_value("instance/zone").strip()
    zone = zone_value.rsplit("/", 1)[-1]

    region, separator, _ = zone.rpartition("-")
    if separator == "" or region == "":
        raise ValueError(f"Invalid zone format returned by metadata server: {zone_value!r}")
    return region.lower()


@functools.lru_cache(maxsize=1)
def is_running_on_gcp() -> bool:
    """Whether this process is running on a GCP instance (GCE or TPU VM).

    Probes the GCE instance metadata server (``metadata.google.internal``), which is
    reachable only from inside GCP. An unreachable server (connection/DNS failure) means
    we are off GCP. A reachable server is reported as on-GCP regardless of payload, so a
    genuine on-GCP misconfiguration surfaces later (in `get_current_gcp_region`) rather
    than being silently treated as off-GCP here.
    """
    try:
        _read_gce_metadata_value("instance/zone")
    except ValueError:
        return False
    return True


def get_metadata_access_token() -> str:
    """Get and cache an access token for calling Cloud Storage APIs."""
    token_refresh_buffer_seconds = 30
    cached_token = getattr(get_metadata_access_token, "cached_token", None)
    cached_token_expiry = getattr(get_metadata_access_token, "cached_token_expiry_monotonic", 0.0)

    now = time.monotonic()
    if cached_token is not None and now < cached_token_expiry:
        return cached_token

    response = _read_gce_metadata_value("instance/service-accounts/default/token")
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid token response from metadata server: {response!r}") from exc

    access_token = str(payload.get("access_token", "")).strip()
    if access_token == "":
        raise ValueError(f"Token response did not contain access_token: {payload}")

    expires_in_raw = payload.get("expires_in", 0)
    try:
        expires_in = int(expires_in_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Token response had invalid expires_in={expires_in_raw!r}") from exc

    get_metadata_access_token.cached_token = access_token
    get_metadata_access_token.cached_token_expiry_monotonic = now + max(0, expires_in - token_refresh_buffer_seconds)
    return access_token


def _extract_gcs_bucket(gs_uri: str) -> str:
    parsed = urllib.parse.urlparse(gs_uri)
    if parsed.scheme != "gs" or parsed.netloc == "":
        raise ValueError(f"Expected a valid gs:// URI, got {gs_uri!r}")
    return parsed.netloc


@functools.cache
def get_bucket_location(bucket: str) -> tuple[str, str]:
    """Look up a GCS bucket location and location type."""
    if bucket == "":
        raise ValueError("Bucket name cannot be empty.")

    bucket_metadata_url_template = "https://storage.googleapis.com/storage/v1/b/{bucket}"
    token = get_metadata_access_token()
    encoded_bucket = urllib.parse.quote(bucket, safe="")
    response = _read_text_from_url(
        bucket_metadata_url_template.format(bucket=encoded_bucket),
        headers={"Authorization": f"Bearer {token}"},
    )

    try:
        payload = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid bucket metadata response for {bucket!r}: {response!r}") from exc

    location = str(payload.get("location", "")).strip().lower()
    if location == "":
        raise ValueError(f"Bucket metadata for {bucket!r} did not include location: {payload}")

    location_type = str(payload.get("locationType", "unknown")).strip().lower()
    return location, location_type


def iter_gcs_paths(obj: Any) -> list[tuple[str, str]]:
    """Recursively find all gs:// URIs in an object tree."""
    found_paths: list[tuple[str, str]] = []
    visited: set[int] = set()

    def _walk(value: Any, field_path: str) -> None:
        if isinstance(value, str):
            if value.startswith("gs://"):
                found_paths.append((field_path, value))
            return
        if isinstance(value, bytes | bytearray):
            return

        if dataclasses.is_dataclass(value):
            value_id = id(value)
            if value_id in visited:
                return
            visited.add(value_id)
            for field in dataclasses.fields(value):
                _walk(getattr(value, field.name), f"{field_path}.{field.name}")
            return

        if isinstance(value, Mapping):
            value_id = id(value)
            if value_id in visited:
                return
            visited.add(value_id)
            for key, nested_value in value.items():
                _walk(nested_value, f"{field_path}[{key!r}]")
            return

        if isinstance(value, Sequence):
            value_id = id(value)
            if value_id in visited:
                return
            visited.add(value_id)
            for index, nested_value in enumerate(value):
                _walk(nested_value, f"{field_path}[{index}]")

    _walk(obj, "config")
    return found_paths


def validate_config_gcs_regions(
    config: Any,
    *,
    allowlisted_buckets: Collection[str] | None = None,
) -> None:
    """Check GCS access and region constraints before reading training data.

    Off GCP, reject unlisted buckets before making any GCS requests.
    On GCP, require those buckets to share the instance's region to avoid cross-region costs.
    """
    allowlisted_buckets = {"openpi-assets"} if allowlisted_buckets is None else allowlisted_buckets
    normalized_allowlist = {bucket.lower() for bucket in allowlisted_buckets}
    on_gcp = is_running_on_gcp()
    current_region: str | None = None

    for field_path, gs_uri in iter_gcs_paths(config):
        bucket = _extract_gcs_bucket(gs_uri)
        if bucket.lower() in normalized_allowlist:
            continue

        if not on_gcp:
            raise ValueError(
                f"Config references {field_path}={gs_uri!r}, but this machine is not on GCP. "
                "Set the path to a local or shared filesystem copy."
            )

        # On GCP the metadata server is reachable, so a failure here is a malformed-zone bug,
        # which `get_current_gcp_region` surfaces with its own message.
        if current_region is None:
            current_region = get_current_gcp_region()

        try:
            bucket_location, location_type = get_bucket_location(bucket)
        except ValueError as exc:
            raise ValueError(
                f"Failed validating {field_path}={gs_uri!r}: could not get metadata for bucket {bucket!r} ({exc})."
            ) from exc

        if bucket_location != current_region:
            raise ValueError(
                f"GCS region mismatch for {field_path}={gs_uri!r}: current_region={current_region!r}, "
                f"bucket={bucket!r}, bucket_location={bucket_location!r}, location_type={location_type!r}. "
                f"Allowed buckets: {sorted(normalized_allowlist)!r}."
            )
