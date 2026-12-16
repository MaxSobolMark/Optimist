import dataclasses

import pytest

from optimist.tpu import config


@pytest.mark.parametrize(
    ("tpu_type", "expected_hosts"),
    [
        ("v6e-4", 1),
        ("v6e-8", 1),
        ("v6e-16", 4),
        ("v6e-64", 16),
        ("v5e-8", 1),
        ("v5e-32", 8),
        ("v5e-128", 32),
        ("v4-8", 1),
        ("v4-32", 4),
        ("v4-128", 16),
    ],
)
def test_worker_count_per_family(tpu_type, expected_hosts) -> None:
    assert config.get_worker_count(tpu_type) == expected_hosts


_RESOLUTION_CASES = [
    ("v6e-8", "ada", None),
    ("v5e-64", "ada", None),
    ("v4-32", "ada", None),
    ("v5e-64", "bob", "europe-v5e-spot"),
    ("v5e-64", "bob", "europe-v5e-a-spot"),
    ("v6e-64", "ada", "us-east1-v6e-spot"),
    ("v4-64", "ada", "us-central2-v4-local"),
]


@pytest.mark.parametrize(("tpu_type", "user", "profile"), _RESOLUTION_CASES)
def test_user_and_deployment_are_resolved_independently(tpu_type, user, profile) -> None:
    """Placement comes from the deployment (family default or profile); ownership, bucket and paths
    from the user, with the bucket chosen by the deployment's region."""
    family = tpu_type.split("-")[0]
    deployment = config.TPU_DEPLOYMENTS[family] if profile is None else config.TPU_PROFILES[profile]
    user_config = config.TPU_USERS[user]

    resolved = config.get_tpu_config(tpu_type, user=user, profile=profile)

    assert resolved.zone == deployment.zone
    assert resolved.is_spot == deployment.is_spot
    assert resolved.resource_owner == user_config.resource_owner
    assert resolved.gcs_bucket_region == config.region_from_zone(deployment.zone)
    assert resolved.gcs_bucket == user_config.gcs_buckets_by_region[resolved.gcs_bucket_region]
    expected_accelerator = f"v5litepod-{tpu_type.split('-')[1]}" if family == "v5e" else tpu_type
    assert resolved.accelerator_type == expected_accelerator


@pytest.mark.parametrize(("tpu_type", "user", "profile"), _RESOLUTION_CASES)
def test_remote_paths_live_under_the_users_storage_root(tpu_type, user, profile) -> None:
    resolved = config.get_tpu_config(tpu_type, user=user, profile=profile)
    if resolved.uses_nfs:
        assert resolved.user_nfs_root == f"{resolved.nfs_mount_path}/{resolved.nfs_directory}"
        root = resolved.user_nfs_root
    else:
        assert resolved.user_nfs_root is None
        root = resolved.remote_home
    assert resolved.default_working_dir.startswith(f"{root}/")
    assert resolved.default_shared_cache_root.startswith(f"{root}/")


@pytest.mark.parametrize(("tpu_type", "profile"), [("v6e-64", "us-east1-v6e-spot"), ("v4-64", "us-central2-v4-local")])
def test_local_disk_profiles_do_not_use_nfs(tpu_type, profile) -> None:
    assert not config.get_tpu_config(tpu_type, user="ada", profile=profile).uses_nfs


@pytest.mark.parametrize("bad_tpu_type", ["v3-8", "tpu-8", "v5", "v5e", "8", "v6e-eight"])
def test_unknown_or_malformed_tpu_type_is_rejected(bad_tpu_type) -> None:
    with pytest.raises(ValueError, match="Unknown TPU type"):
        config.get_tpu_config(bad_tpu_type, user="ada")


def test_profile_cannot_be_combined_with_another_tpu_family() -> None:
    with pytest.raises(ValueError, match="is for v5e"):
        config.get_tpu_config("v6e-8", user="ada", profile="europe-v5e-spot")


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown TPU profile"):
        config.get_tpu_config("v5e-64", user="ada", profile="does-not-exist")


def test_unknown_user_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown TPU user"):
        config.get_tpu_config("v5e-64", user="does-not-exist")


def test_user_requires_bucket_in_deployment_region(monkeypatch) -> None:
    # A synthetic user with no bucket at all, so the assertion holds whatever regions the example lab's users cover.
    monkeypatch.setitem(
        config.TPU_USERS,
        "nobucket",
        dataclasses.replace(config.TPU_USERS["ada"], resource_owner="nobucket", gcs_buckets_by_region={}),
    )
    with pytest.raises(ValueError, match="has no GCS bucket configured"):
        config.get_tpu_config("v4-32", user="nobucket")


@pytest.mark.parametrize(
    ("default", "override", "expected"),
    [
        (True, None, True),
        (False, None, False),
        (False, True, True),
        (True, False, False),
    ],
)
def test_resolve_is_spot(default, override, expected) -> None:
    assert config.resolve_is_spot(config_is_spot=default, spot_override=override) is expected


@pytest.mark.parametrize(
    ("zone", "expected_region"),
    [
        ("europe-west4-b", "europe-west4"),
        ("us-central2-b", "us-central2"),
    ],
)
def test_region_from_zone(zone, expected_region) -> None:
    assert config.region_from_zone(zone) == expected_region


@pytest.mark.parametrize("zone", ["", "europe-west4", "-b", "europe-west4-1", "europe-west4-b-extra"])
def test_region_from_zone_rejects_malformed_zone(zone) -> None:
    with pytest.raises(ValueError, match="Invalid zone"):
        config.region_from_zone(zone)


def test_region_guard_passes_for_registered_deployments() -> None:
    for tpu_type in ("v6e-8", "v5e-64", "v4-32"):
        config.check_bucket_region_matches_zone(config.get_tpu_config(tpu_type, user="ada"))
    for profile_name in ("europe-v5e-spot", "europe-v5e-a-spot"):
        config.check_bucket_region_matches_zone(config.get_tpu_config("v5e-64", user="bob", profile=profile_name))
    config.check_bucket_region_matches_zone(config.get_tpu_config("v6e-64", user="ada", profile="us-east1-v6e-spot"))


def test_region_guard_rejects_mismatch() -> None:
    mismatched = dataclasses.replace(
        config.get_tpu_config("v5e-64", user="ada"),
        gcs_bucket_region="us-central2",
    )
    with pytest.raises(ValueError, match="region mismatch"):
        config.check_bucket_region_matches_zone(mismatched)


@pytest.mark.parametrize(
    ("tpu_type", "resource_owner", "is_spot", "expected_prefix"),
    [
        ("v5e-64", "ada", False, "v5e-ada-64"),
        ("v5e-64", "ada", True, "v5e-ada-spot-64"),
        ("v5e-64", "bob", True, "v5e-bob-spot-64"),
        ("v6e-8", "ada", True, "v6e-ada-spot-8"),
        ("v4-32", "ada", False, "v4-ada-32"),
        ("v4-32", "bob", False, "v4-bob-32"),
    ],
)
def test_tpu_prefix_encodes_owner_and_capacity(
    tpu_type,
    resource_owner,
    is_spot,
    expected_prefix,
) -> None:
    assert config.get_tpu_name_prefix(tpu_type, resource_owner=resource_owner, is_spot=is_spot) == expected_prefix


@pytest.mark.parametrize(
    ("tpu_name", "expected_type"),
    [
        ("v4-32", "v4-32"),
        ("v4-32-0", "v4-32"),
        ("v6e-ada-8-3", "v6e-8"),
        ("v5e-ada-128", "v5e-128"),
        ("v5e-bob-spot-64-0", "v5e-64"),
        ("v5e-carol-spot-64", "v5e-64"),
    ],
)
def test_infer_tpu_type_from_managed_name(tpu_name, expected_type) -> None:
    assert config.infer_tpu_type_from_name(tpu_name) == expected_type


@pytest.mark.parametrize("resource_owner", ["ada", "tpu"])
@pytest.mark.parametrize("is_spot", [True, False])
@pytest.mark.parametrize("tpu_type", ["v6e-8", "v5e-64", "v4-32"])
def test_prefix_and_inference_round_trip(tpu_type, is_spot, resource_owner) -> None:
    prefix = config.get_tpu_name_prefix(tpu_type, resource_owner=resource_owner, is_spot=is_spot)
    assert config.infer_tpu_type_from_name(prefix) == tpu_type
    assert config.infer_tpu_type_from_name(f"{prefix}-0") == tpu_type


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "randomname",
        "v5e-ada",
        "v5e-ada-spot",
        "v5e-ada-foo-0",
        "v5e--64-0",
        "v5e-ada-64-0-extra",
    ],
)
def test_infer_tpu_type_rejects_unparseable_names(bad_name) -> None:
    with pytest.raises(ValueError, match="infer TPU type"):
        config.infer_tpu_type_from_name(bad_name)


# =============================================================================
# Pod-name parsing and the destruction gate
# =============================================================================


@pytest.mark.parametrize(
    ("tpu_name", "owner", "is_spot", "size", "index"),
    [
        ("v6e-alice-spot-32-0", "alice", True, 32, 0),
        ("v6e-carol-spot-32-1", "carol", True, 32, 1),
        ("v5e-ada-64-0", "ada", False, 64, 0),
        ("v5e-ada-128", "ada", False, 128, None),
        ("v5e-tpu-64-0", "tpu", False, 64, 0),
    ],
)
def test_parse_pod_name_decomposes_the_grammar(tpu_name, owner, is_spot, size, index):
    parsed = config.parse_pod_name(tpu_name)
    assert parsed is not None
    assert (parsed.owner, parsed.is_spot, parsed.size, parsed.index) == (owner, is_spot, size, index)


@pytest.mark.parametrize(
    "bad_name",
    ["randomname", "v4-8-alice-0", "v5e-ada-spot", "v6e-ada-x-0", "v6e-ada-spot-east1-64-0", "v6e-ada-64-0-1"],
)
def test_parse_pod_name_returns_none_for_unparseable_names(bad_name):
    """Unparseable names are an answer, not an exception.

    The safety gates run this on every pod they are asked to touch, including hand-made
    names that predate the grammar (`v4-8-alice-0` is a real one), so raising here
    would take down a launcher that is supervising a live run.
    """
    assert config.parse_pod_name(bad_name) is None


def test_a_shape_only_legacy_name_is_not_read_as_an_owner():
    """`v4-64-0` is a real pod, and the grammar must not invent an owner for it.

    Its tokens fit `{family}-{owner}-{size}` exactly as well as they fit the older
    shape-only `{family}-{size}-{index}`, and nothing but the numeric owner slot
    separates the two. Read the wrong way it becomes owner "64" of size 0, which
    `infer_tpu_type_from_name` turns into the nonexistent type "v4-0" -- a bogus answer
    delivered silently, which is worse than no answer.
    """
    assert config.parse_pod_name("v4-64-0") is None


def _ada_config():
    """A resolved config for the example lab's user "ada", on the v6e family default (europe-west4-a, spot).

    None of the destruction-gate tests below care about the specific zone/region, only about `resource_owner`.
    """
    return config.get_tpu_config("v6e-32", user="ada")


def test_another_owners_pod_is_refused():
    """A borrowed pod is not ours to recreate; doing so claims capacity in their namespace."""
    with pytest.raises(config.PodDestructionRefusedError, match="belongs to 'carol'"):
        config.check_destruction_allowed("v6e-carol-spot-32-0", _ada_config(), tpu_state="READY", api_is_spot=True)


def test_another_owners_pod_is_allowed_once_cleared():
    config.check_destruction_allowed(
        "v6e-carol-spot-32-0", _ada_config(), tpu_state="READY", api_is_spot=True, allow_foreign_pod=True
    )


def test_unparseable_name_is_refused():
    with pytest.raises(config.PodDestructionRefusedError, match="parse an owner"):
        config.check_destruction_allowed("v4-8-ada-0x", _ada_config(), tpu_state="READY", api_is_spot=True)


def test_unreadable_state_is_refused():
    """An unreadable state cannot even establish that there is something to destroy."""
    with pytest.raises(config.PodDestructionRefusedError, match="could not be read"):
        config.check_destruction_allowed(
            "v6e-ada-spot-32-0", _ada_config(), tpu_state=config.TPU_STATE_UNKNOWN, api_is_spot=None
        )


def test_absent_pod_is_allowed_since_there_is_nothing_to_destroy():
    """Recreating a pod the API says is gone is a plain create, so nothing is at risk."""
    config.check_destruction_allowed(
        "v6e-ada-spot-32-0", _ada_config(), tpu_state=config.TPU_STATE_NOT_FOUND, api_is_spot=None
    )


def test_unknown_capacity_is_refused():
    """Absence of proof is not proof of spot: an unreadable capacity field must not act."""
    with pytest.raises(config.PodDestructionRefusedError, match=r"whether .* runs on spot"):
        config.check_destruction_allowed("v6e-ada-spot-32-0", _ada_config(), tpu_state="READY", api_is_spot=None)


def test_reserved_capacity_is_refused_even_with_a_spot_shaped_name():
    """The API outranks the name.

    The `-spot` segment is written only by pods this launcher created, so it can never
    authorize a deletion -- only the API's own answer can.
    """
    with pytest.raises(config.PodDestructionRefusedError, match="not spot capacity"):
        config.check_destruction_allowed("v6e-ada-spot-32-0", _ada_config(), tpu_state="READY", api_is_spot=False)


def test_our_live_spot_pod_may_be_recreated():
    config.check_destruction_allowed("v6e-ada-spot-32-0", _ada_config(), tpu_state="READY", api_is_spot=True)


def test_a_name_without_the_spot_marker_is_reserved():
    """The launcher writes `spot` into every spot pod it creates, so a name lacking it is
    reserved by convention -- and reserved capacity is never destroyed automatically.

    The API agreeing that the pod is preemptible does not rescue it. That combination is
    a contradiction between two sources, and a contradiction is not proof; the pod is
    most likely a legacy spot pod named before the marker existed, which is exactly the
    kind of long-lived pod that should not be torn down by a retry loop.
    """
    with pytest.raises(config.PodDestructionRefusedError, match="no 'spot' segment"):
        config.check_destruction_allowed("v5e-ada-64-0", _ada_config(), tpu_state="READY", api_is_spot=True)


def test_clearing_a_borrowed_pod_does_not_also_clear_reserved_capacity():
    """Ownership and capacity are independent axes, and `allow_foreign_pod` moves only one.

    Its whole meaning is "this pod's owner said we could use it", which is not a claim
    about what the pod costs to lose. Without this, one flag intended to unblock a
    borrowed spot pod would quietly also unblock deleting a borrowed reservation.
    """
    with pytest.raises(config.PodDestructionRefusedError, match="no 'spot' segment"):
        config.check_destruction_allowed(
            "v5e-carol-64-0", _ada_config(), tpu_state="READY", api_is_spot=True, allow_foreign_pod=True
        )


def test_a_vanished_reserved_pod_is_not_silently_reprovisioned():
    """ "Nothing to delete" is not the same as "safe to recreate".

    An absent pod normally passes, because the recreate degenerates to a plain create.
    For a reserved name it must not: reprovisioning consumes an allocation, and a
    reserved pod that disappeared did so for a reason worth a human looking at -- it
    cannot have been preempted.
    """
    with pytest.raises(config.PodDestructionRefusedError, match="no 'spot' segment"):
        config.check_destruction_allowed(
            "v4-ada-32-1", _ada_config(), tpu_state=config.TPU_STATE_NOT_FOUND, api_is_spot=None
        )


@pytest.mark.parametrize("user", sorted(user for user, entry in config.TPU_USERS.items() if entry.supervisor_tpu))
def test_a_supervisor_pod_resolves_to_a_deployment_with_shared_storage(user: str) -> None:
    """A launcher handed to the supervisor pod runs out of the working dir, so the pod must mount an NFS export, and
    it must be the user's own pod."""
    supervisor_tpu = config.TPU_USERS[user].supervisor_tpu
    supervisor_config = config.get_tpu_config(config.infer_tpu_type_from_name(supervisor_tpu), user=user)
    assert supervisor_config.uses_nfs
    assert config.parse_pod_name(supervisor_tpu).owner == config.TPU_USERS[user].resource_owner
