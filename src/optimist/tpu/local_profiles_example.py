"""An example lab for the TPU launcher: copy it to `local_profiles.py` (listed in `.gitignore`) and fill in your own.

`optimist.tpu.config` reads `local_profiles.py` at import. It registers:

* `USERS`: one entry per person who launches TPUs, keyed by the name passed to `run_on_tpu.py --user`. A user owns
  the resource names of the pods it creates (`<family>-<resource_owner>[-spot]-<size>-<index>`), a directory on each
  deployment's NFS share, and a GCS bucket per region its jobs write to. Choose a unique `resource_owner`
  made of lowercase letters and digits with at least one letter. Hyphens separate the fields of a pod name.
* `DEPLOYMENTS`: the default placement of each TPU family (`v4`, `v5e`, `v6e`): its GCP project, zone, spot or
  reserved capacity, TPU runtime, and the NFS share its pods mount (both None for a deployment without one, whose
  checkout and caches then live on each host's disk).
* `PROFILES`: named placements selected with `run_on_tpu.py --tpu-profile`, usually a family deployment with a few
  fields changed (another zone, spot capacity, no NFS).

The supervisor and target pod must mount the same NFS export at the same path. The example supervisor
uses the v5e share. To launch on another share, pass `--supervise-from-here` on a machine that stays online.
Handoff reads LIBTPU_INIT_ARGS and Slack settings from the supervisor service's environment.
Keep credentials out of this file. The launcher copies it to the remote checkout even though Git ignores it.

The values below are placeholders. The TPU tests run against this file, so it must stay a valid lab.
"""

import dataclasses

from optimist.tpu.config import TPUDeploymentConfig
from optimist.tpu.config import TPUUserConfig

USERS = {
    "ada": TPUUserConfig(
        resource_owner="ada",
        nfs_directory="ada",
        remote_home="/home/ada",
        gcs_buckets_by_region={
            "europe-west4": "ada-europe-west4",
            "us-central1": "ada-us-central1",
            "us-east1": "ada-us-east1",
            "us-central2": "ada-us-central2",
        },
        # A long-lived pod of ada's that runs her launchers, so none of them stays on the laptop that typed the command.
        supervisor_tpu="v5e-ada-256-0",
    ),
    "bob": TPUUserConfig(
        resource_owner="bob",
        nfs_directory="bob",
        remote_home="/home/bob",
        gcs_buckets_by_region={"europe-west4": "bob-europe-west4"},
    ),
    "carol": TPUUserConfig(
        resource_owner="carol",
        nfs_directory="carol",
        remote_home="/home/carol",
        gcs_buckets_by_region={"us-east1": "carol-us-east1", "europe-west4": "carol-europe-west4"},
    ),
}

DEPLOYMENTS = {
    "v6e": TPUDeploymentConfig(
        family="v6e",
        zone="europe-west4-a",
        project="your-gcp-project",
        is_spot=True,
        runtime_version="v2-alpha-tpuv6e",
        nfs_server="10.0.0.2:/europe_west4_a",
        nfs_mount_path="/nfs/shared",
    ),
    "v5e": TPUDeploymentConfig(
        family="v5e",
        zone="europe-west4-b",
        project="your-gcp-project",
        is_spot=False,
        runtime_version="v2-alpha-tpuv5-lite",
        nfs_server="10.0.0.3:/europe",
        nfs_mount_path="/nfs/shared",
    ),
    "v4": TPUDeploymentConfig(
        family="v4",
        zone="us-central2-b",
        project="your-gcp-project",
        is_spot=False,
        runtime_version="tpu-ubuntu2204-base",
        nfs_server="10.0.0.4:/us_central2",
        nfs_mount_path="/nfs/shared",
    ),
}

PROFILES = {
    "us-central2-v4-local": dataclasses.replace(DEPLOYMENTS["v4"], nfs_server=None, nfs_mount_path=None),
    "us-east1-v6e-spot": dataclasses.replace(
        DEPLOYMENTS["v6e"], zone="us-east1-d", nfs_server=None, nfs_mount_path=None
    ),
    "us-central1-v6e-spot": dataclasses.replace(
        DEPLOYMENTS["v6e"], zone="us-central1-b", nfs_server=None, nfs_mount_path=None
    ),
    "europe-v5e-spot": dataclasses.replace(DEPLOYMENTS["v5e"], is_spot=True),
    "europe-v5e-a-spot": dataclasses.replace(DEPLOYMENTS["v5e"], zone="europe-west4-a", is_spot=True),
    "europe-v5e-a-local-spot": dataclasses.replace(
        DEPLOYMENTS["v5e"], zone="europe-west4-a", is_spot=True, nfs_server=None, nfs_mount_path=None
    ),
    # v6e pods in europe-west4-a mounting the v5e share instead of their own, so they share the v5e pods' checkout,
    # venv and caches.
    "europe-v6e-shared-nfs-spot": dataclasses.replace(
        DEPLOYMENTS["v6e"], nfs_server=DEPLOYMENTS["v5e"].nfs_server, nfs_mount_path=DEPLOYMENTS["v5e"].nfs_mount_path
    ),
}
