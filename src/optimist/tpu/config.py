"""TPU users, deployments, and accelerator configuration."""

from collections.abc import Mapping
import dataclasses
import posixpath
import re

from optimist.tpu.gcloud import TPU_STATE_NOT_FOUND
from optimist.tpu.gcloud import TPU_STATE_UNKNOWN

_SUPPORTED_TPU_FAMILIES = frozenset({"v4", "v5e", "v6e"})


@dataclasses.dataclass(frozen=True, kw_only=True)
class TPUUserConfig:
    """Storage and resource namespaces owned by one TPU user."""

    resource_owner: str
    nfs_directory: str
    remote_home: str
    gcs_buckets_by_region: Mapping[str, str]
    ssh_user: str | None = None
    supervisor_tpu: str | None = None
    """Pod whose worker 0 runs this user's launchers, so none stays on the machine that typed the command. Only a
    launch whose working dir is on the NFS export this pod mounts is handed to it; any other is refused and needs
    --supervise-from-here. None keeps every launcher where it is started."""

    def __post_init__(self) -> None:
        # A hyphen can masquerade as a capacity marker. Numeric owners collide with legacy shape-only names.
        owner = self.resource_owner
        if not isinstance(owner, str) or not re.fullmatch(r"[a-z0-9]+", owner) or owner.isdigit():
            raise ValueError(
                f"Invalid resource_owner {owner!r}. Use a single lowercase alphanumeric token with at least one letter."
            )


@dataclasses.dataclass(frozen=True, kw_only=True)
class TPUDeploymentConfig:
    """Infrastructure shared by users of one TPU deployment."""

    family: str
    zone: str
    project: str
    is_spot: bool
    runtime_version: str
    nfs_server: str | None
    nfs_mount_path: str | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class TPUConfigWithType(TPUDeploymentConfig):
    """A concrete TPU shape resolved for an explicitly selected user."""

    user: str
    resource_owner: str
    nfs_directory: str
    remote_home: str
    gcs_bucket: str
    gcs_bucket_region: str
    ssh_user: str | None
    tpu_type: str
    accelerator_type: str

    @property
    def uses_nfs(self) -> bool:
        """Return whether this deployment has a configured NFS filesystem."""
        return self.nfs_server is not None and self.nfs_mount_path is not None

    @property
    def user_nfs_root(self) -> str | None:
        """Return the selected user's NFS root, or ``None`` for local-disk deployments."""
        if not self.uses_nfs:
            return None
        assert self.nfs_mount_path is not None
        return posixpath.join(self.nfs_mount_path, self.nfs_directory)

    @property
    def default_working_dir(self) -> str:
        """Return the standard remote checkout path for this repository."""
        root = self.user_nfs_root or self.remote_home
        return posixpath.join(root, "batch_value_learning")

    @property
    def default_shared_cache_root(self) -> str:
        """Return the standard cache root for this deployment."""
        if self.user_nfs_root is not None:
            return posixpath.join(self.user_nfs_root, "optimist_cache")
        return posixpath.join(self.remote_home, ".cache", "optimist_tpu")


# The lab: users, family deployments and named profiles, registered from `local_profiles.py` (listed in `.gitignore`),
# since project, zone, bucket and account details are facts about a lab, not about the code. Copy
# `local_profiles_example.py` to start one.
TPU_USERS: dict[str, TPUUserConfig] = {}
TPU_DEPLOYMENTS: dict[str, TPUDeploymentConfig] = {}
TPU_PROFILES: dict[str, TPUDeploymentConfig] = {}


def load_profiles(lab) -> None:
    """Register `lab`'s `USERS`, `DEPLOYMENTS` and `PROFILES` (a `local_profiles.py`-style module), replacing any
    registered before."""
    for registry, name in ((TPU_USERS, "USERS"), (TPU_DEPLOYMENTS, "DEPLOYMENTS"), (TPU_PROFILES, "PROFILES")):
        registry.clear()
        registry.update(getattr(lab, name))
    unknown_families = sorted(set(TPU_DEPLOYMENTS) - _SUPPORTED_TPU_FAMILIES)
    if unknown_families:
        raise ValueError(f"{lab.__name__} deploys unsupported TPU families {unknown_families}.")


class PodDestructionRefusedError(Exception):
    """Raised when a pod cannot be shown to be safe to delete or recreate."""


# Only the module being absent is tolerated -- a ModuleNotFoundError raised from *inside* it names a different module
# and propagates, so a genuine broken dependency there is never mistaken for "no lab configured".
#
# The plain `import X.Y.Z as Z` form is required here, not `from optimist.tpu import local_profiles`: the latter raises
# a bare ImportError (not ModuleNotFoundError) naming the PARENT package ("optimist.tpu") when the submodule is absent,
# which is indistinguishable from a real broken-dependency failure elsewhere in the parent package. The plain-import
# form raises ModuleNotFoundError naming the submodule itself ("optimist.tpu.local_profiles") only when that exact file
# is missing, and propagates any other error (e.g. a bad import inside local_profiles.py) under its own name.
try:
    import optimist.tpu.local_profiles as local_profiles
except ModuleNotFoundError as error:
    if error.name != "optimist.tpu.local_profiles":
        raise
else:
    load_profiles(local_profiles)

_NO_LAB = "Copy src/optimist/tpu/local_profiles_example.py to local_profiles.py and fill in your lab."


def _parse_tpu_type(tpu_type: str) -> tuple[str, int]:
    """Parse the family and numeric shape component of a TPU type."""
    family, separator, size_text = tpu_type.partition("-")
    if family not in _SUPPORTED_TPU_FAMILIES or not separator or not size_text.isdigit():
        expected = ", ".join(f"{family}-*" for family in sorted(_SUPPORTED_TPU_FAMILIES))
        raise ValueError(f"Unknown TPU type: {tpu_type}. Expected one of {expected}")
    return family, int(size_text)


def get_tpu_user(user: str) -> TPUUserConfig:
    """Return a registered TPU user configuration."""
    try:
        return TPU_USERS[user]
    except KeyError:
        raise ValueError(f"Unknown TPU user: {user!r}. Known users: {sorted(TPU_USERS)}. {_NO_LAB}") from None


def get_tpu_config(
    tpu_type: str,
    *,
    user: str,
    profile: str | None = None,
) -> TPUConfigWithType:
    """Resolve a TPU shape, deployment, and explicitly selected user.

    Args:
        tpu_type: TPU family and shape, such as ``v6e-8`` or ``v5e-128``.
        user: Key in :data:`TPU_USERS`. There is deliberately no default user.
        profile: Optional key in :data:`TPU_PROFILES`. A profile may change
            deployment fields but must belong to the requested TPU family.

    Raises:
        ValueError: If the TPU type, user, or profile is unknown; if the profile
            belongs to another family; or if the user has no bucket in the
            deployment region.
    """
    family, _ = _parse_tpu_type(tpu_type)
    if profile is None:
        if family not in TPU_DEPLOYMENTS:
            raise ValueError(f"No {family} deployment is registered. {_NO_LAB}")
        deployment = TPU_DEPLOYMENTS[family]
    else:
        try:
            deployment = TPU_PROFILES[profile]
        except KeyError:
            raise ValueError(
                f"Unknown TPU profile: {profile!r}. Known profiles: {sorted(TPU_PROFILES)}. {_NO_LAB}"
            ) from None
        if deployment.family != family:
            raise ValueError(
                f"TPU profile {profile!r} is for {deployment.family}, but requested TPU type {tpu_type!r} is {family}"
            )

    return _resolve_tpu_config(tpu_type, user=user, deployment=deployment)


def _resolve_tpu_config(
    tpu_type: str,
    *,
    user: str,
    deployment: TPUDeploymentConfig,
) -> TPUConfigWithType:
    """Bind one deployment candidate to a user, shape, and regional bucket."""
    family, size = _parse_tpu_type(tpu_type)
    user_config = get_tpu_user(user)
    if deployment.family != family:
        raise ValueError(f"Deployment family {deployment.family!r} does not match TPU type {tpu_type!r}")

    bucket_region = region_from_zone(deployment.zone)
    try:
        gcs_bucket = user_config.gcs_buckets_by_region[bucket_region]
    except KeyError:
        raise ValueError(f"TPU user {user!r} has no GCS bucket configured for region {bucket_region!r}") from None

    accelerator_type = f"v5litepod-{size}" if family == "v5e" else tpu_type
    return TPUConfigWithType(
        family=deployment.family,
        zone=deployment.zone,
        project=deployment.project,
        is_spot=deployment.is_spot,
        runtime_version=deployment.runtime_version,
        nfs_server=deployment.nfs_server,
        nfs_mount_path=deployment.nfs_mount_path,
        user=user,
        resource_owner=user_config.resource_owner,
        nfs_directory=user_config.nfs_directory,
        remote_home=user_config.remote_home,
        gcs_bucket=gcs_bucket,
        gcs_bucket_region=bucket_region,
        ssh_user=user_config.ssh_user,
        tpu_type=tpu_type,
        accelerator_type=accelerator_type,
    )


def resolve_is_spot(*, config_is_spot: bool, spot_override: bool | None) -> bool:
    """Resolve a tri-state launch override against the deployment default."""
    return config_is_spot if spot_override is None else spot_override


def get_tpu_name_prefix(tpu_type: str, *, resource_owner: str, is_spot: bool) -> str:
    """Return the user- and capacity-scoped prefix used for TPU resource names."""
    family, size = _parse_tpu_type(tpu_type)
    capacity_suffix = "-spot" if is_spot else ""
    return f"{family}-{resource_owner}{capacity_suffix}-{size}"


@dataclasses.dataclass(frozen=True)
class PodName:
    """A pod name decomposed into the fields the naming grammar encodes."""

    family: str
    owner: str
    is_spot: bool
    size: int
    index: int | None


def parse_pod_name(tpu_name: str) -> PodName | None:
    """Non-raising inverse of `get_tpu_name_prefix`.

    Accepts the full grammar `{family}-{owner}[-spot]-{size}[-{index}]` for ANY owner,
    where `{family}` and `{owner}` are the first two hyphen tokens, the literal `spot` is
    an optional capacity marker, `{size}` is the numeric shape, and `{index}` is an optional trailing integer. Legacy
    capacity-agnostic names (`v5e-example-64-0`, written before spot was encoded) are the
    no-`spot` case and parse unchanged.

    Returns None rather than raising, because the safety gates call this on every pod
    they are asked to touch -- including hand-made names that predate the grammar (e.g.
    `v4-8-alice-0`) -- and an unparseable name has to be an answer they can act on
    conservatively, not an exception that takes down a supervising launcher.

    NOTE: `is_spot` reflects only what the NAME claims, and the two directions of that
    claim are not symmetric. The launcher writes the marker for every spot pod it
    creates, so by convention a name WITHOUT it is reserved and is refused destruction --
    the absence is a veto. The presence of the marker grants nothing, because a name is
    just a string someone typed; only the API's own answer authorizes a deletion. See
    `check_destruction_allowed`.
    """
    parts = tpu_name.split("-")
    if len(parts) < 3:
        return None
    family, owner, *tail = parts
    if tail and tail[0] == "spot":
        is_spot = True
        tail = tail[1:]
    else:
        is_spot = False

    # tail is <size> [<index>].
    if len(tail) not in (1, 2) or not all(token.isdigit() for token in tail):
        return None
    size = tail[0]
    index_token = tail[1] if len(tail) == 2 else None

    # A numeric owner is rejected because it is the ONLY thing distinguishing
    # `{family}-{owner}-{size}` from the shape-only `{family}-{size}-{index}` that exists
    # in the fleet (`v4-64-0`). Without this, that pod parses as owner "64" of size 0 and
    # `infer_tpu_type_from_name` hands back the nonexistent type "v4-0" instead of
    # failing. Owners are usernames, so none is ever all digits.
    if not (family and owner and not owner.isdigit()):
        return None
    return PodName(
        family=family,
        owner=owner,
        is_spot=is_spot,
        size=int(size),
        index=int(index_token) if index_token is not None else None,
    )


def check_destruction_allowed(
    tpu_name: str,
    config: TPUConfigWithType,
    *,
    tpu_state: str,
    api_is_spot: bool | None,
    allow_foreign_pod: bool = False,
) -> None:
    """Raise unless deleting and recreating this pod is provably safe.

    Deleting a pod is unrecoverable -- reserved capacity may not be re-grantable and a
    collaborator's pod may be running their work -- so this authorizes only on positive
    proof and refuses on every absence of one:

    - The name must parse, and a name without a `spot` segment is reserved by
      convention, which refuses. An unparseable name refuses too: it is the same absence
      of proof, and pods predating the naming grammar do exist.
    - The owner must be ours, unless `allow_foreign_pod` records that the owner cleared
      it. Ownership and capacity are independent, so that clearance never waives the
      capacity checks -- a borrowed pod on reserved capacity is still reserved.
    - A pod that still exists must ALSO be reported preemptible by the API. The name and
      the API must agree, and they are not interchangeable: the name is only ever a veto
      (see `parse_pod_name`), while the API is the only thing that authorizes. `None`
      means the field could not be read, which refuses.
    - An unreadable state refuses, since it cannot even be established whether there is
      anything there to destroy.

    A pod the API reports absent is allowed through only once its NAME has already
    cleared the checks above: there is nothing to delete, so what follows is a plain
    create governed by the launch's own spot setting. A reserved name is refused before
    reaching that point, so a vanished reserved pod is never silently reprovisioned.

    Args:
        tpu_name: Pod about to be destroyed and recreated.
        config: Resolved deployment config, supplying the expected `resource_owner`.
        tpu_state: Three-way state from `gcloud.get_tpu_state`.
        api_is_spot: What the API reports about the pod's preemptibility; None when it
            could not be determined. Ignored when the pod does not exist.
        allow_foreign_pod: Set only when the pod's owner has actually cleared its use.

    Raises:
        PodDestructionRefusedError: naming the condition that failed, so a refusal can be
            acted on rather than merely observed.
    """
    parsed = parse_pod_name(tpu_name)
    if parsed is None:
        raise PodDestructionRefusedError(
            f"Could not parse an owner out of '{tpu_name}', so it cannot be shown to be ours. Expected "
            "'<family>-<owner>[-spot]-<size>[-<index>]'."
        )
    if not parsed.is_spot:
        raise PodDestructionRefusedError(
            f"The name '{tpu_name}' carries no 'spot' segment, which by convention means reserved capacity. "
            "Reserved pods are never deleted or recreated automatically. A pod on spot capacity that predates "
            "the marker reaches this too, and is deliberately treated the same way."
        )

    if parsed.owner != config.resource_owner and not allow_foreign_pod:
        raise PodDestructionRefusedError(
            f"{tpu_name} belongs to '{parsed.owner}', not '{config.resource_owner}'. Destroying another "
            "collaborator's pod would take down whatever they are running on it."
        )

    if tpu_state == TPU_STATE_UNKNOWN:
        raise PodDestructionRefusedError(
            f"The state of {tpu_name} could not be read, so it cannot be established whether there is "
            "anything to destroy. Check credentials and connectivity."
        )
    if tpu_state == TPU_STATE_NOT_FOUND:
        return

    if api_is_spot is None:
        raise PodDestructionRefusedError(
            f"Could not determine whether {tpu_name} runs on spot capacity, so it cannot be shown safe to "
            "destroy. A reserved pod must never be deleted by mistake."
        )
    if not api_is_spot:
        raise PodDestructionRefusedError(
            f"{tpu_name} is not spot capacity. Only spot pods are deleted and recreated automatically, "
            "because reserved capacity may not be re-grantable once released."
        )


def infer_tpu_type_from_name(tpu_name: str) -> str:
    """Recover a TPU type from a managed or historical resource name.

    Accepts ``{family}-{owner}[-spot]-{size}[-{index}]`` and the historical
    ``{family}-{size}[-{index}]`` form used by reserved v4 resources (``v4-32``, ``v4-32-0``), which predates the owner token and
    must stay recognized as-is.
    """
    parts = tpu_name.split("-")
    if len(parts) in (2, 3) and parts[1].isdigit() and (len(parts) == 2 or parts[2].isdigit()):
        family, size = parts[:2]
        _parse_tpu_type(f"{family}-{size}")
        return f"{family}-{size}"

    parsed = parse_pod_name(tpu_name)
    if parsed is None:
        raise ValueError(f"Could not infer TPU type from {tpu_name!r}")
    tpu_type = f"{parsed.family}-{parsed.size}"
    _parse_tpu_type(tpu_type)
    return tpu_type


def get_worker_count(tpu_type: str) -> int:
    """Return the number of TPU hosts represented by an accelerator shape.

    v5e and v6e shape numbers count chips. Slices of up to eight chips are one host (v5e-8 and v6e-8 are a
    single eight-chip VM), and larger slices are built from four-chip hosts. v4 shape numbers count
    TensorCores, with eight TensorCores per host.
    """
    family, size = _parse_tpu_type(tpu_type)
    if family == "v4":
        return max(1, size // 8)
    if size <= 8:
        return 1
    return size // 4


def region_from_zone(zone: str) -> str:
    """Return the GCP region containing ``zone``."""
    region, separator, zone_suffix = zone.rpartition("-")
    if not separator or not region or len(zone_suffix) != 1 or not zone_suffix.isalpha():
        raise ValueError(f"Invalid zone {zone!r}; expected '<region>-<zone-letter>'")
    return region


def check_bucket_region_matches_zone(tpu_config: TPUConfigWithType) -> None:
    """Reject cross-region TPU and GCS deployments."""
    zone_region = region_from_zone(tpu_config.zone)
    if tpu_config.gcs_bucket_region == zone_region:
        return

    message = (
        f"GCS region mismatch: bucket {tpu_config.gcs_bucket!r} is in {tpu_config.gcs_bucket_region!r}, "
        f"but TPU zone {tpu_config.zone!r} is in {zone_region!r}. Cross-region checkpoint I/O incurs egress costs."
    )
    raise ValueError(f"{message} Select a same-region deployment.")
