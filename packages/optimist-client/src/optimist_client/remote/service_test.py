import json
import socket
import stat
import sys
import time

import pytest

from optimist_client.remote import __main__ as cli
from optimist_client.remote import hosts
from optimist_client.remote import process
from optimist_client.remote import service

_UNIFIED_STUB_TEMPLATE = """#!/usr/bin/env python3
import os
import socket
import subprocess
import sys
import threading
import time

os.environ["HOME"] = "__FAKE_HOME__"

argv = sys.argv[1:]
forwards = []
tunnel_mode = False
index = 0
while index < len(argv):
    arg = argv[index]
    if arg == "-N":
        tunnel_mode = True
        index += 1
    elif arg == "-L":
        local_port_str, remote_bind, remote_port_str = argv[index + 1].split(":")
        forwards.append((int(local_port_str), remote_bind, int(remote_port_str)))
        index += 2
    elif arg in ("-p", "-o", "-i"):
        index += 2
    else:
        index += 1

if tunnel_mode:

    def _pump(source, destination):
        try:
            while True:
                chunk = source.recv(65536)
                if not chunk:
                    break
                destination.sendall(chunk)
        except OSError:
            pass

    def _proxy_one(client_socket, remote_bind, remote_port):
        try:
            backend_socket = socket.create_connection((remote_bind, remote_port), timeout=2.0)
        except OSError:
            client_socket.close()
            return
        threading.Thread(target=_pump, args=(client_socket, backend_socket), daemon=True).start()
        _pump(backend_socket, client_socket)

    def _serve_forward(local_port, remote_bind, remote_port):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", local_port))
        listener.listen(8)
        while True:
            client_socket, _ = listener.accept()
            threading.Thread(target=_proxy_one, args=(client_socket, remote_bind, remote_port), daemon=True).start()

    for local_port, remote_bind, remote_port in forwards:
        threading.Thread(target=_serve_forward, args=(local_port, remote_bind, remote_port), daemon=True).start()

    while True:
        time.sleep(0.1)
else:
    sys.exit(subprocess.call(["bash", "-c", argv[-1]]))
"""


_EXITS_ON_REQUEST_STUB_TEMPLATE = """#!/usr/bin/env python3
import os
import socket
import sys
import time

if "-N" not in sys.argv:
    # `status()` probes the server through this stub too, and reads this exit code as "no pidfile": not alive.
    sys.exit(__EXIT_NO_PIDFILE__)
forward_spec = sys.argv[sys.argv.index("-L") + 1]
listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", int(forward_spec.split(":")[0])))
listener.listen(1)
while not os.path.exists("__EXIT_MARKER__"):
    time.sleep(0.05)
sys.exit(7)
"""


def _write_unified_stub(tmp_path, fake_remote_home):
    stub_path = tmp_path / "unified_ssh_stub.py"
    stub_path.write_text(_UNIFIED_STUB_TEMPLATE.replace("__FAKE_HOME__", str(fake_remote_home)))
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return str(stub_path)


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return server_socket.getsockname()[1]


def _servers_one_of_which_is_already_running(host, fake_remote_home):
    """Servers `launched_here` and `already_running` on `host`, the latter already started by another entry."""
    servers = {
        name: service.RemoteServerSpec(
            name=name,
            host="stub",
            workdir=str(fake_remote_home),
            command="sleep 30",
            remote_port=_find_free_port(),
            local_port=_find_free_port(),
            health_check="none",
        )
        for name in ("launched_here", "already_running")
    }
    service.RemoteServing(service.RemoteServingConfig(hosts={"stub": host}, servers=servers)).start_servers(
        ["already_running"]
    )
    return servers


def _write_silent_server_fleet(tmp_path, host, workdir, local_port):
    """A fleet file with one server that never answers its health check, reached through `host`."""
    fleet = {
        "hosts": {"stub": {"address": host.address, "ssh_executable": host.ssh_executable}},
        "servers": {
            "silent": {
                "host": "stub",
                "workdir": str(workdir),
                "command": "sleep 30",
                "remote_port": _find_free_port(),
                "local_port": local_port,
                "health_check": "healthz",
                "health_timeout_s": 1.0,
            }
        },
    }
    config_path = tmp_path / "fleet.json"
    config_path.write_text(json.dumps(fleet))
    return config_path


@pytest.fixture
def stub_host(tmp_path):
    fake_remote_home = tmp_path / "fake_remote_home"
    fake_remote_home.mkdir()
    stub = _write_unified_stub(tmp_path, fake_remote_home)
    return hosts.SshHost(address="doesnotmatter", ssh_executable=stub), fake_remote_home


class TestRemoteServingConfigFromJson:
    def test_round_trip(self, tmp_path):
        config_path = tmp_path / "fleet.json"
        config_path.write_text(
            json.dumps(
                {
                    "hosts": {
                        "gpu-box": {"address": "user@gpu-box", "port": 2200, "identity_file": "/keys/id_ed25519"},
                    },
                    "servers": {
                        "pi0": {
                            "host": "gpu-box",
                            "workdir": "~/dev/optimist",
                            "command": "uv run scripts/serve_policy.py --port=8000",
                            "remote_port": 8000,
                            "local_port": 18000,
                            "env": {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"},
                            "health_check": "healthz",
                        }
                    },
                }
            )
        )

        config = service.RemoteServingConfig.from_json(str(config_path))

        assert config.hosts["gpu-box"].address == "user@gpu-box"
        assert config.hosts["gpu-box"].port == 2200
        assert config.hosts["gpu-box"].identity_file == "/keys/id_ed25519"
        spec = config.servers["pi0"]
        assert spec.name == "pi0"
        assert spec.remote_port == 8000
        assert spec.local_port == 18000
        assert dict(spec.env) == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}
        assert spec.health_check == "healthz"

    def test_unknown_top_level_key_raises(self, tmp_path):
        config_path = tmp_path / "fleet.json"
        config_path.write_text(json.dumps({"hosts": {}, "servers": {}, "bogus": True}))
        with pytest.raises(ValueError, match="bogus"):
            service.RemoteServingConfig.from_json(str(config_path))

    def test_unknown_host_key_raises(self, tmp_path):
        config_path = tmp_path / "fleet.json"
        config_path.write_text(json.dumps({"hosts": {"h": {"address": "a", "bogus": 1}}, "servers": {}}))
        with pytest.raises(ValueError, match="bogus"):
            service.RemoteServingConfig.from_json(str(config_path))

    def test_unknown_server_key_raises(self, tmp_path):
        config_path = tmp_path / "fleet.json"
        raw = {
            "hosts": {"h": {"address": "a"}},
            "servers": {
                "s": {
                    "host": "h",
                    "workdir": "w",
                    "command": "c",
                    "remote_port": 1,
                    "local_port": 2,
                    "bogus": True,
                }
            },
        }
        config_path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="bogus"):
            service.RemoteServingConfig.from_json(str(config_path))

    def test_a_server_that_asks_for_a_reverse_forward_is_refused_as_an_unknown_key(self, tmp_path):
        config_path = tmp_path / "fleet.json"
        raw = {
            "hosts": {"h": {"address": "a"}},
            "servers": {
                "s": {"host": "h", "workdir": "w", "command": "c", "remote_port": 1, "local_port": 2, "reverse": True}
            },
        }
        config_path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="reverse"):
            service.RemoteServingConfig.from_json(str(config_path))

    def test_dangling_host_reference_raises(self, tmp_path):
        config_path = tmp_path / "fleet.json"
        raw = {
            "hosts": {"h": {"address": "a"}},
            "servers": {
                "s": {"host": "does-not-exist", "workdir": "w", "command": "c", "remote_port": 1, "local_port": 2}
            },
        }
        config_path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="unknown host"):
            service.RemoteServingConfig.from_json(str(config_path))


class TestRemoteServingOrchestration:
    def test_start_tunnel_health_stop_round_trip(self, stub_host):
        host, fake_remote_home = stub_host
        remote_port = _find_free_port()
        local_port = _find_free_port()
        spec = service.RemoteServerSpec(
            name="httpd",
            host="stub",
            workdir=str(fake_remote_home),
            command="{python} -m http.server {port} --bind 127.0.0.1".format(python=sys.executable, port=remote_port),
            remote_port=remote_port,
            local_port=local_port,
            health_check="tcp",
            health_timeout_s=10.0,
        )
        config = service.RemoteServingConfig(hosts={"stub": host}, servers={"httpd": spec})
        serving = service.RemoteServing(config, stop_servers_on_exit=True)

        with serving:
            status = serving.status()
            assert status["httpd"]["alive"] is True
            assert status["httpd"]["tunnel_open"] is True
            with socket.create_connection(("127.0.0.1", local_port), timeout=2.0):
                pass

        assert not (fake_remote_home / ".optimist_remote" / "run" / "httpd.pid").exists()
        assert serving.status()["httpd"]["alive"] is False

    @pytest.mark.parametrize("stop_servers_on_exit", [False, True])
    def test_an_entry_that_fails_part_way_releases_what_it_started(self, stub_host, stop_servers_on_exit):
        host, fake_remote_home = stub_host
        local_port = _find_free_port()
        spec = service.RemoteServerSpec(
            name="silent",
            host="stub",
            workdir=str(fake_remote_home),
            command="sleep 30",
            remote_port=_find_free_port(),
            local_port=local_port,
            health_check="healthz",
            health_timeout_s=1.0,
        )
        config = service.RemoteServingConfig(hosts={"stub": host}, servers={"silent": spec})
        serving = service.RemoteServing(config, stop_servers_on_exit=stop_servers_on_exit)

        try:
            with pytest.raises(RuntimeError, match="never became healthy"):
                with serving:
                    pass

            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", local_port), timeout=2.0)
            assert serving.status()["silent"]["alive"] is not stop_servers_on_exit
        finally:
            serving.stop_servers()

    def test_a_failed_entry_stops_the_servers_it_launched_and_leaves_one_another_entry_runs(self, stub_host):
        host, fake_remote_home = stub_host
        servers = _servers_one_of_which_is_already_running(host, fake_remote_home)
        config = service.RemoteServingConfig(hosts={"stub": host}, servers=servers)
        serving = service.RemoteServing(config, stop_servers_on_exit=True)

        try:
            with pytest.raises(hosts.RemoteCommandError, match="pidfile already exists"):
                with serving:
                    pass

            assert serving.status(["already_running"])["already_running"]["alive"]
            assert not serving.status(["launched_here"])["launched_here"]["alive"]
        finally:
            serving.stop_servers()

    def test_a_failed_second_entry_leaves_running_the_servers_an_earlier_entry_launched(self, stub_host):
        host, fake_remote_home = stub_host
        spec = service.RemoteServerSpec(
            name="launched_earlier",
            host="stub",
            workdir=str(fake_remote_home),
            command="sleep 30",
            remote_port=_find_free_port(),
            local_port=_find_free_port(),
            health_check="none",
        )
        config = service.RemoteServingConfig(hosts={"stub": host}, servers={"launched_earlier": spec})
        serving = service.RemoteServing(config, stop_servers_on_exit=True)
        serving.bring_up()

        try:
            serving.close_tunnels()
            with pytest.raises(hosts.RemoteCommandError, match="pidfile already exists"):
                serving.bring_up()

            assert serving.status()["launched_earlier"]["alive"]
        finally:
            serving.stop_servers()

    def test_the_up_verb_leaves_running_the_server_another_entry_runs_when_startup_fails(self, stub_host, tmp_path):
        host, fake_remote_home = stub_host
        servers = _servers_one_of_which_is_already_running(host, fake_remote_home)
        fleet = {
            "hosts": {"stub": {"address": host.address, "ssh_executable": host.ssh_executable}},
            "servers": {
                name: {
                    "host": spec.host,
                    "workdir": spec.workdir,
                    "command": spec.command,
                    "remote_port": spec.remote_port,
                    "local_port": spec.local_port,
                    "health_check": spec.health_check,
                }
                for name, spec in servers.items()
            },
        }
        config_path = tmp_path / "fleet.json"
        config_path.write_text(json.dumps(fleet))

        try:
            with pytest.raises(hosts.RemoteCommandError, match="pidfile already exists"):
                cli.main(["--config", str(config_path), "up", "--stop-on-exit"])

            assert process.is_alive(host, "already_running")
            assert not process.is_alive(host, "launched_here")
        finally:
            process.stop_remote_process(host, "already_running")
            process.stop_remote_process(host, "launched_here")

    def test_stopping_servers_goes_on_past_an_unreachable_host_and_then_raises_its_error(self, stub_host, tmp_path):
        host, fake_remote_home = stub_host
        unreachable_stub = tmp_path / "unreachable_ssh_stub.sh"
        unreachable_stub.write_text("#!/bin/sh\necho 'ssh: connect to host: Connection timed out' >&2\nexit 255\n")
        unreachable_stub.chmod(unreachable_stub.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        unreachable_host = hosts.SshHost(address="gone", ssh_executable=str(unreachable_stub))
        command = {"workdir": str(fake_remote_home), "command": "sleep 30", "health_check": "none"}
        servers = {
            "gone_server": service.RemoteServerSpec(
                name="gone_server", host="gone", remote_port=_find_free_port(), local_port=_find_free_port(), **command
            ),
            "reachable_server": service.RemoteServerSpec(
                name="reachable_server",
                host="stub",
                remote_port=_find_free_port(),
                local_port=_find_free_port(),
                **command,
            ),
        }
        config = service.RemoteServingConfig(hosts={"stub": host, "gone": unreachable_host}, servers=servers)
        serving = service.RemoteServing(config)
        serving.start_servers(["reachable_server"])
        assert serving.status(["reachable_server"])["reachable_server"]["alive"]

        with pytest.raises(hosts.RemoteCommandError, match="rc=255"):
            serving.stop_servers()

        assert not serving.status(["reachable_server"])["reachable_server"]["alive"]

    def test_a_failed_entry_raises_its_own_error_when_releasing_what_it_started_fails_too(self, stub_host, monkeypatch):
        host, fake_remote_home = stub_host
        spec_fields = {"host": "stub", "workdir": str(fake_remote_home), "command": "sleep 30"}
        servers = {
            "stuck_first": service.RemoteServerSpec(
                name="stuck_first",
                remote_port=_find_free_port(),
                local_port=_find_free_port(),
                health_check="none",
                **spec_fields,
            ),
            "silent": service.RemoteServerSpec(
                name="silent",
                remote_port=_find_free_port(),
                local_port=_find_free_port(),
                health_check="healthz",
                health_timeout_s=1.0,
                **spec_fields,
            ),
        }
        config = service.RemoteServingConfig(hosts={"stub": host}, servers=servers)
        serving = service.RemoteServing(config, stop_servers_on_exit=True)
        real_stop = process.stop_remote_process

        def stop_that_fails_for_the_first_server(stop_host, name, **kwargs):
            if name == "stuck_first":
                raise hosts.RemoteCommandError(["ssh"], 255, "unreachable")
            return real_stop(stop_host, name, **kwargs)

        monkeypatch.setattr(service._process, "stop_remote_process", stop_that_fails_for_the_first_server)

        try:
            with pytest.raises(RuntimeError, match="never became healthy"):
                with serving:
                    pass

            assert not serving.status(["silent"])["silent"]["alive"]
        finally:
            real_stop(host, "stuck_first")

    def test_the_up_verb_releases_what_it_started_when_startup_fails(self, stub_host, tmp_path):
        host, fake_remote_home = stub_host
        local_port = _find_free_port()
        config_path = _write_silent_server_fleet(tmp_path, host, fake_remote_home, local_port)

        try:
            with pytest.raises(RuntimeError, match="never became healthy"):
                cli.main(["--config", str(config_path), "up", "--stop-on-exit"])

            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", local_port), timeout=2.0)
            assert not process.is_alive(host, "silent")
        finally:
            process.stop_remote_process(host, "silent")

    def test_the_up_verb_raises_its_startup_error_when_releasing_what_it_started_fails_too(
        self, stub_host, tmp_path, monkeypatch
    ):
        host, fake_remote_home = stub_host
        config_path = _write_silent_server_fleet(tmp_path, host, fake_remote_home, _find_free_port())
        real_stop = process.stop_remote_process

        def stop_that_cannot_reach_the_host(stop_host, name, **kwargs):
            raise hosts.RemoteCommandError(["ssh"], 255, "unreachable")

        monkeypatch.setattr(service._process, "stop_remote_process", stop_that_cannot_reach_the_host)

        try:
            with pytest.raises(RuntimeError, match="never became healthy"):
                cli.main(["--config", str(config_path), "up", "--stop-on-exit"])
        finally:
            real_stop(host, "silent")

    def test_the_up_verb_stops_the_servers_even_when_closing_a_tunnel_fails(self, stub_host, tmp_path, monkeypatch):
        host, fake_remote_home = stub_host
        config_path = _write_silent_server_fleet(tmp_path, host, fake_remote_home, _find_free_port())
        real_close_tunnels = service.RemoteServing.close_tunnels

        def close_tunnels_that_fails(serving):
            real_close_tunnels(serving)
            raise OSError("could not close the tunnel")

        monkeypatch.setattr(service.RemoteServing, "close_tunnels", close_tunnels_that_fails)

        try:
            with pytest.raises(RuntimeError, match="never became healthy"):
                cli.main(["--config", str(config_path), "up", "--stop-on-exit"])

            assert not process.is_alive(host, "silent")
        finally:
            process.stop_remote_process(host, "silent")

    def test_the_status_verb_leaves_out_the_tunnel_state_it_cannot_see(self, stub_host, tmp_path, capsys):
        host, fake_remote_home = stub_host
        config_path = _write_silent_server_fleet(tmp_path, host, fake_remote_home, _find_free_port())

        cli.main(["--config", str(config_path), "status"])

        output = capsys.readouterr().out
        assert "silent: " in output
        assert "alive=False" in output
        assert "tunnel_open" not in output
        assert "held by the blocking `up` process" in output

    def test_status_reports_a_tunnel_whose_ssh_process_died_as_closed(self, tmp_path):
        exit_marker = tmp_path / "exit_now"
        stub_path = tmp_path / "exits_on_request_ssh_stub.py"
        stub_path.write_text(
            _EXITS_ON_REQUEST_STUB_TEMPLATE.replace("__EXIT_MARKER__", str(exit_marker)).replace(
                "__EXIT_NO_PIDFILE__", str(process._EXIT_NO_PIDFILE)
            )
        )
        stub_path.chmod(stub_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
        spec = service.RemoteServerSpec(
            name="forwarded_server",
            host="stub",
            workdir=str(tmp_path),
            command="sleep 30",
            remote_port=_find_free_port(),
            local_port=_find_free_port(),
            health_check="none",
        )
        host = hosts.SshHost(address="doesnotmatter", ssh_executable=str(stub_path))
        config = service.RemoteServingConfig(hosts={"stub": host}, servers={"forwarded_server": spec})
        serving = service.RemoteServing(config)
        serving.open_tunnels()
        try:
            running = serving.status()["forwarded_server"]
            assert running["tunnel_open"] is True
            assert running["tunnel_exit_code"] is None

            exit_marker.write_text("")
            deadline = time.monotonic() + 10.0
            while serving.status()["forwarded_server"]["tunnel_open"] and time.monotonic() < deadline:
                time.sleep(0.05)

            exited = serving.status()["forwarded_server"]
            assert exited["tunnel_open"] is False
            assert exited["tunnel_exit_code"] == 7
        finally:
            serving.close_tunnels()

    def test_wait_healthy_failure_embeds_log_tail(self, stub_host):
        host, fake_remote_home = stub_host
        remote_port = _find_free_port()
        local_port = _find_free_port()
        spec = service.RemoteServerSpec(
            name="silent",
            host="stub",
            workdir=str(fake_remote_home),
            command="echo booting-but-never-listens; sleep 30",
            remote_port=remote_port,
            local_port=local_port,
            health_check="healthz",
            health_timeout_s=1.0,
        )
        config = service.RemoteServingConfig(hosts={"stub": host}, servers={"silent": spec})
        serving = service.RemoteServing(config)

        try:
            serving.start_servers()
            serving.open_tunnels()
            with pytest.raises(RuntimeError, match="never became healthy") as exc_info:
                serving.wait_healthy(poll_interval_s=0.1)
            assert "booting-but-never-listens" in str(exc_info.value)
        finally:
            serving.close_tunnels()
            serving.stop_servers()

    def test_wait_healthy_failure_survives_a_missing_log_file(self, stub_host):
        # E.g. `up --no-launch` against a server started outside this tool: there is no log file
        # at the default path, so tail_remote_log itself raises. That must not replace the real
        # health failure — it should be embedded as enrichment text instead.
        host, fake_remote_home = stub_host
        remote_port = _find_free_port()
        local_port = _find_free_port()
        spec = service.RemoteServerSpec(
            name="never-started",
            host="stub",
            workdir=str(fake_remote_home),
            command="sleep 30",
            remote_port=remote_port,
            local_port=local_port,
            health_check="healthz",
            health_timeout_s=1.0,
        )
        config = service.RemoteServingConfig(hosts={"stub": host}, servers={"never-started": spec})
        serving = service.RemoteServing(config)

        try:
            # Deliberately no start_servers(): no process, and no log file at the default path.
            serving.open_tunnels()
            with pytest.raises(RuntimeError, match="never became healthy") as exc_info:
                serving.wait_healthy(poll_interval_s=0.1)
            assert "remote log tail unavailable" in str(exc_info.value)
        finally:
            serving.close_tunnels()
