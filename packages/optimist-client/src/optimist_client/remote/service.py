"""Fleet config parsing and the `RemoteServing` orchestrator.

`RemoteServingConfig` parses a small JSON fleet description (stdlib-parseable on a bare
ORIN/robot — no `yaml` dependency) into `SshHost`/`RemoteServerSpec` objects, validating strictly:
unknown keys and server specs that reference an undeclared host both raise at load time, not at
first use. `RemoteServing` then ties `process`, `tunnel`, and `health` together into the single
client-side entry point: start remote servers, open the tunnels to reach them, and health-check
them through the forwarded ports.
"""

import dataclasses
import json
import logging
from typing import Any
from typing import Dict
from typing import List
from typing import Mapping
from typing import Optional
from typing import Sequence
from typing import Tuple

from optimist_client.remote import health as _health
from optimist_client.remote import hosts as _hosts
from optimist_client.remote import process as _process
from optimist_client.remote import tunnel as _tunnel

logger = logging.getLogger(__name__)

_VALID_HEALTH_CHECKS = ("tcp", "healthz", "none")

_HOST_KEYS = ("address", "port", "identity_file", "ssh_options", "ssh_executable", "connect_timeout_s")
_SERVER_KEYS = (
    "host",
    "workdir",
    "command",
    "remote_port",
    "local_port",
    "env",
    "health_check",
    "health_timeout_s",
    "log_file",
    "pid_file",
)


@dataclasses.dataclass(frozen=True)
class RemoteServerSpec:
    """One server to launch on a remote host and reach through a forwarded local port.

    Attributes:
        name: Logical server name; also the `process.py` process name and CLI `logs <name>` key.
        host: Key into the fleet config's `hosts` map.
        workdir: Directory to `cd` into on the remote host before running `command`.
        command: The command line to run remotely.
        remote_port: Port `command` binds on the remote host.
        local_port: Local port the tunnel forwards to `remote_port`.
        env: `(key, value)` pairs exported into the remote command's environment.
        health_check: `"tcp"`, `"healthz"`, or `"none"`.
        health_timeout_s: How long to wait for the health check before raising. Generous by
            default (600s): checkpoint load + first JAX compile dominate readiness, and
            `serve_policy.py` only binds its socket once the policy is fully constructed, so a
            successful probe already means "ready", not merely "process started".
        log_file: Overrides the default `~/.optimist_remote/logs/<name>.log`.
        pid_file: Overrides the default `~/.optimist_remote/run/<name>.pid`.
    """

    name: str
    host: str
    workdir: str
    command: str
    remote_port: int
    local_port: int
    env: Tuple[Tuple[str, str], ...] = ()
    health_check: str = "healthz"
    health_timeout_s: float = 600.0
    log_file: Optional[str] = None
    pid_file: Optional[str] = None

    def __post_init__(self) -> None:
        if self.health_check not in _VALID_HEALTH_CHECKS:
            raise ValueError(
                "RemoteServerSpec({!r}).health_check must be one of {}, got {!r}".format(
                    self.name, _VALID_HEALTH_CHECKS, self.health_check
                )
            )


def _raise_on_unknown_keys(context: str, raw: Mapping[str, Any], allowed_keys: Sequence[str]) -> None:
    unknown = sorted(set(raw.keys()) - set(allowed_keys))
    if unknown:
        raise ValueError("Unknown key(s) in {}: {}; allowed keys are {}".format(context, unknown, sorted(allowed_keys)))


def _host_from_json(name: str, raw: Mapping[str, Any]) -> _hosts.SshHost:
    _raise_on_unknown_keys("hosts[{!r}]".format(name), raw, _HOST_KEYS)
    kwargs = dict(raw)
    if "ssh_options" in kwargs:
        kwargs["ssh_options"] = tuple(kwargs["ssh_options"])
    return _hosts.SshHost(**kwargs)


def _env_from_json(raw_env: Any) -> Tuple[Tuple[str, str], ...]:
    if isinstance(raw_env, dict):
        return tuple(raw_env.items())
    return tuple(tuple(pair) for pair in raw_env)


def _server_spec_from_json(
    name: str, raw: Mapping[str, Any], known_hosts: Mapping[str, _hosts.SshHost]
) -> RemoteServerSpec:
    _raise_on_unknown_keys("servers[{!r}]".format(name), raw, _SERVER_KEYS)
    if "host" not in raw:
        raise ValueError("servers[{!r}] is missing required key 'host'".format(name))
    if raw["host"] not in known_hosts:
        raise ValueError(
            "servers[{!r}] references unknown host {!r}; known hosts are {}".format(
                name, raw["host"], sorted(known_hosts.keys())
            )
        )
    kwargs = dict(raw)
    if "env" in kwargs:
        kwargs["env"] = _env_from_json(kwargs["env"])
    return RemoteServerSpec(name=name, **kwargs)


@dataclasses.dataclass(frozen=True)
class RemoteServingConfig:
    """A parsed fleet config: named hosts and named servers that run on them."""

    hosts: Dict[str, _hosts.SshHost]
    servers: Dict[str, RemoteServerSpec]

    @staticmethod
    def from_json(path: str) -> "RemoteServingConfig":
        """Parses a fleet JSON config (`{"hosts": {...}, "servers": {...}}`).

        Raises:
            ValueError: on an unknown top-level/host/server key, or a server referencing an
                undeclared host.
        """
        with open(path) as config_file:
            raw = json.load(config_file)
        _raise_on_unknown_keys("config", raw, ("hosts", "servers"))
        hosts = {
            host_name: _host_from_json(host_name, host_raw) for host_name, host_raw in raw.get("hosts", {}).items()
        }
        servers = {
            server_name: _server_spec_from_json(server_name, server_raw, hosts)
            for server_name, server_raw in raw.get("servers", {}).items()
        }
        return RemoteServingConfig(hosts=hosts, servers=servers)


class RemoteServing:
    """Client-side orchestrator over a `RemoteServingConfig`.

    Starts remote servers, opens SSH tunnels to them (one `SshTunnel` per host, carrying every
    server on that host), and health-checks them through the forwarded local ports. As a context
    manager, entering starts+tunnels+waits and exiting always closes tunnels; it stops the remote
    servers on exit only when constructed with `stop_servers_on_exit=True` — by default, remote
    servers outlive the orchestrator (so a client can reconnect later without relaunching). An
    entry that fails part-way closes the tunnels it opened and, with `stop_servers_on_exit=True`, stops the servers it
    launched, leaving any other server of the config running.
    """

    def __init__(self, config: RemoteServingConfig, stop_servers_on_exit: bool = False) -> None:
        self._config = config
        self._stop_servers_on_exit = stop_servers_on_exit
        self._tunnels: Dict[str, _tunnel.SshTunnel] = {}  # host name -> tunnel this instance opened.
        self._launched_server_names: List[str] = []  # servers `start_servers` launched since `bring_up` last began.

    def _iter_specs(self, names: Optional[Sequence[str]]) -> List[RemoteServerSpec]:
        if names is None:
            return list(self._config.servers.values())
        return [self._config.servers[name] for name in names]

    def start_servers(self, names: Optional[Sequence[str]] = None) -> None:
        for spec in self._iter_specs(names):
            host = self._config.hosts[spec.host]
            _process.start_remote_process(
                host,
                spec.name,
                command=spec.command,
                workdir=spec.workdir,
                env=spec.env,
                pid_file=spec.pid_file,
                log_file=spec.log_file,
            )
            self._launched_server_names.append(spec.name)

    def open_tunnels(self, names: Optional[Sequence[str]] = None, ready_timeout_s: float = 30.0) -> None:
        specs_by_host = {}
        for spec in self._iter_specs(names):
            specs_by_host.setdefault(spec.host, []).append(spec)
        for host_name, specs in specs_by_host.items():
            if host_name in self._tunnels:
                raise RuntimeError("A tunnel to host {!r} is already open".format(host_name))
            host = self._config.hosts[host_name]
            forwards = tuple(
                _tunnel.TunnelForward(local_port=spec.local_port, remote_port=spec.remote_port) for spec in specs
            )
            ssh_tunnel = _tunnel.SshTunnel(host, forwards)
            ssh_tunnel.open(ready_timeout_s=ready_timeout_s)
            self._tunnels[host_name] = ssh_tunnel

    def wait_healthy(self, names: Optional[Sequence[str]] = None, poll_interval_s: float = 1.0) -> None:
        for spec in self._iter_specs(names):
            if spec.health_check == "none":
                continue
            host = self._config.hosts[spec.host]

            def probe(spec: RemoteServerSpec = spec) -> None:
                if spec.health_check == "tcp":
                    _health.probe_tcp(spec.local_port)
                else:
                    _health.probe_healthz(spec.local_port)

            try:
                _health.wait_until_ready(probe, timeout_s=spec.health_timeout_s, poll_interval_s=poll_interval_s)
            except Exception as error:
                # Enrich the real failure with the remote log tail; if fetching the tail itself
                # fails (e.g. `up --no-launch` against a server started outside this tool, with
                # no log file at the default path), that must not replace the health failure
                # we're already raising — so it's embedded as text, not left to propagate.
                try:
                    log_tail = _process.tail_remote_log(host, spec.name, log_file=spec.log_file)
                except _hosts.RemoteCommandError as tail_error:
                    log_tail = "remote log tail unavailable: {}".format(tail_error)
                raise RuntimeError(
                    "Server {!r} on {} never became healthy: {}\n--- remote log tail ({}) ---\n{}".format(
                        spec.name, host.address, error, spec.name, log_tail
                    )
                ) from error

    def status(self, names: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
        """Per server: whether its remote process is alive, and whether the tunnel this instance opened to its host
        is still running (`tunnel_exit_code` is the exit code of a tunnel that has died). An instance that opened no
        tunnels reports none open."""
        result = {}
        for spec in self._iter_specs(names):
            host = self._config.hosts[spec.host]
            ssh_tunnel = self._tunnels.get(spec.host)
            tunnel_exit_code = None if ssh_tunnel is None else ssh_tunnel.poll()
            result[spec.name] = {
                "host": host.address,
                "remote_port": spec.remote_port,
                "local_port": spec.local_port,
                "alive": _process.is_alive(host, spec.name, pid_file=spec.pid_file),
                "tunnel_open": ssh_tunnel is not None and tunnel_exit_code is None,
                "tunnel_exit_code": tunnel_exit_code,
            }
        return result

    def stop_servers(self, names: Optional[Sequence[str]] = None) -> Dict[str, str]:
        """Stops the named servers (all by default) and returns each one's outcome.

        Every server is attempted even when one cannot be stopped (say its host is unreachable), so the others do not
        stay up behind it; the first failure is raised once all have been attempted, and each is logged.
        """
        result = {}
        failures = []
        for spec in self._iter_specs(names):
            host = self._config.hosts[spec.host]
            try:
                result[spec.name] = _process.stop_remote_process(host, spec.name, pid_file=spec.pid_file)
            except Exception as error:
                logger.error("Could not stop server %r on %s: %s", spec.name, host.address, error)
                failures.append(error)
        if failures:
            raise failures[0]
        return result

    def close_tunnels(self) -> None:
        for ssh_tunnel in self._tunnels.values():
            ssh_tunnel.close()
        self._tunnels = {}

    def bring_up(self, launch_servers: bool = True) -> None:
        """Starts the servers (unless `launch_servers` is False), opens the tunnels and waits until every server is
        healthy.

        A failure, an interrupt included, closes the tunnels and, under `stop_servers_on_exit`, stops the servers this
        call launched and no others: a server whose pidfile already existed belongs to whoever started it, as does one
        an earlier call of this instance launched. A failure of that release is logged, and the startup error itself is
        raised.
        """
        self._launched_server_names = []
        # The tunnel processes are started in their own session, so they would outlive this process.
        try:
            if launch_servers:
                self.start_servers()
            self.open_tunnels()
            self.wait_healthy()
        except BaseException:
            try:
                self.release(self._launched_server_names)
            except Exception:
                logger.exception("Releasing what the failed startup had started failed as well")
            raise

    def release(self, server_names: Optional[Sequence[str]] = None) -> None:
        """Closes the tunnels this instance opened, then stops `server_names` (every configured server by default) when
        it was constructed with `stop_servers_on_exit=True`.

        The servers are stopped even when closing a tunnel fails.
        """
        try:
            self.close_tunnels()
        finally:
            if self._stop_servers_on_exit:
                self.stop_servers(server_names)

    def __enter__(self) -> "RemoteServing":
        # `__exit__` does not run when `__enter__` raises, which `bring_up` accounts for.
        self.bring_up()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
        return False
