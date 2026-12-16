"""Client-side orchestration for running optimist policy servers on a remote GPU host and
reaching them from a workstation/robot over SSH tunnels.

Stdlib-only (no new dependency for the ORIN/robot side): SSH commands, port-forward tunnels,
remote process lifecycle, and health checks are composed into one `RemoteServing` orchestrator,
driven either programmatically or via `python -m optimist_client.remote`. See
`docs/remote_inference.md` ("Remote serving over SSH") for the end-to-end recipe.
"""

from optimist_client.remote.hosts import SshHost
from optimist_client.remote.service import RemoteServerSpec
from optimist_client.remote.service import RemoteServing
from optimist_client.remote.service import RemoteServingConfig
from optimist_client.remote.tunnel import SshTunnel
from optimist_client.remote.tunnel import TunnelForward

__all__ = [
    "SshHost",
    "TunnelForward",
    "SshTunnel",
    "RemoteServerSpec",
    "RemoteServingConfig",
    "RemoteServing",
]
