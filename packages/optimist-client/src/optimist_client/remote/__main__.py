"""CLI for `optimist_client.remote`: `python -m optimist_client.remote --config <file> <verb>`.

`up` starts servers (unless `--no-launch`), opens tunnels, waits for health, prints status, then
blocks until Ctrl+C; teardown always closes tunnels and additionally stops remote servers when
`--stop-on-exit` was passed. `tunnel` is `up --no-launch`. `down`, `status`, and `logs` are each
one-shot: they build a fresh `RemoteServing` and query/mutate remote state directly, since remote
server processes (unlike this CLI process's local tunnels) persist across CLI invocations.
"""

import argparse
import signal
import sys
from typing import Any
from typing import Mapping
from typing import Optional
from typing import Sequence

from optimist_client.remote import process as _process
from optimist_client.remote import service as _service


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m optimist_client.remote")
    parser.add_argument("--config", required=True, help="Path to the fleet JSON config.")
    subparsers = parser.add_subparsers(dest="verb", required=True)

    up_parser = subparsers.add_parser("up", help="Start servers, open tunnels, and wait until healthy.")
    up_parser.add_argument("--no-launch", action="store_true", help="Open tunnels only; do not start remote servers.")
    up_parser.add_argument(
        "--stop-on-exit", action="store_true", help="Also stop remote servers when this process exits."
    )

    subparsers.add_parser("status", help="Print the liveness of every configured server.")

    down_parser = subparsers.add_parser("down", help="Stop remote servers.")
    down_parser.add_argument(
        "--tunnels-only",
        action="store_true",
        help="Do not stop servers. Tunnels are held by the `up` process, so this closes nothing.",
    )

    logs_parser = subparsers.add_parser("logs", help="Print a remote server's log tail.")
    logs_parser.add_argument("name", help="Server name from the config.")
    logs_parser.add_argument("-n", "--num-lines", type=int, default=200)

    subparsers.add_parser("tunnel", help="Alias of `up --no-launch`.")
    return parser


def _print_status(status: Mapping[str, Mapping[str, Any]], show_tunnels: bool = True) -> None:
    for name in sorted(status.keys()):
        info = status[name]
        line = "{name}: host={host} {remote}->{local} alive={alive}".format(
            name=name,
            host=info["host"],
            remote=info["remote_port"],
            local=info["local_port"],
            alive=info["alive"],
        )
        if show_tunnels:
            line += " tunnel_open={}".format(info["tunnel_open"])
            if info["tunnel_exit_code"] is not None:
                line += " tunnel_exit_code={}".format(info["tunnel_exit_code"])
        print(line)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    config = _service.RemoteServingConfig.from_json(args.config)

    if args.verb == "logs":
        spec = config.servers[args.name]
        host = config.hosts[spec.host]
        sys.stdout.write(_process.tail_remote_log(host, spec.name, log_file=spec.log_file, num_lines=args.num_lines))
        return

    if args.verb == "status":
        serving = _service.RemoteServing(config)
        _print_status(serving.status(), show_tunnels=False)
        print("Tunnel state is not shown: tunnels are held by the blocking `up` process, which this one cannot see.")
        return

    if args.verb == "down":
        # A fresh CLI invocation never has a live local tunnel handle: tunnels are held by the blocking `up` process
        # and close themselves on its exit. Stopping remote servers is the part of `down` that acts across processes.
        serving = _service.RemoteServing(config)
        if args.tunnels_only:
            print("Tunnels are held by the blocking `up` process and close when it exits; nothing to close here.")
        else:
            for name, outcome in sorted(serving.stop_servers().items()):
                print("{}: {}".format(name, outcome))
        return

    no_launch = args.verb == "tunnel" or getattr(args, "no_launch", False)
    stop_on_exit = getattr(args, "stop_on_exit", False)
    serving = _service.RemoteServing(config, stop_servers_on_exit=stop_on_exit)
    serving.bring_up(launch_servers=not no_launch)
    try:
        _print_status(serving.status())
        print(
            "Up. Press Ctrl+C to close tunnels" + (" and stop servers." if stop_on_exit else " (servers keep running).")
        )
        try:
            signal.pause()
        except KeyboardInterrupt:
            pass
    finally:
        serving.release()


if __name__ == "__main__":
    main()
