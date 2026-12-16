"""Start planner-harness trials on a rig: the operator's side of the robot-use agent.

    python -m apps.planner_harness.launcher --rig apps/planner_harness/rigs/example.json           # Task> menu
    python -m apps.planner_harness.launcher live --rig RIG.json --task "Fold the towel."          # one trial
    python -m apps.planner_harness.launcher reset --rig RIG.json                                  # home the arms
    python -m apps.planner_harness.launcher setup --rig RIG.json                     # the console's Setup page runs it

A trial runs the planner broker (`broker.py`) on a Unix socket here and starts the rig client (the rig file's
`client.command`) on this computer or, with `client.ssh`, on the robot computer, forwarding the socket and any policy
server marked `forward` over that ssh connection. The client's console is this process's terminal (or the eval
console's pipe), and the trial's planner files go to `<runs dir>/<UTC time>-<random>/`, printed as "Trial files".

The models come from the model catalog (`--models`, default `models.json`); the planner and checker are its
entry names. Rig-side settings (server, best-of-N candidates, chunk cap) reach the client through its
environment, and the planner-side ones live in the broker, where a running client's `set NAME VALUE` lines change them.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import readline
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid

from apps.planner_harness import broker
from apps.planner_harness import config as _config
from apps.planner_harness.planner import guide
from apps.planner_harness.planner import providers
from apps.planner_harness.planner import search
from apps.planner_harness.planner import settings as _settings
from apps.planner_harness.planner import task_graph
from apps.planner_harness.planner import trial_log

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = _config.REPO_ROOT
DATA_HOME = pathlib.Path(os.environ.get("PLANNER_HARNESS_HOME", "~/.local/share/planner_harness")).expanduser()
MODES = ("menu", "live", "reset", "setup")
ON_OFF = ("on", "off")


@dataclasses.dataclass(frozen=True)
class RigOptions:
    """A trial's rig-side settings: which policy server the client asks, its best of N, and whether the client seeds
    each episode's history with a sweep before its first request."""

    server: _config.Server
    candidates: int
    until_max_chunks: int = 5
    seed_history: bool = False

    def validate(self, rig: _config.Rig) -> None:
        if not 1 <= self.candidates <= 16:
            raise ValueError("Best of N takes 1 to 16 candidates.")
        if self.candidates > 1 and not self.server.values:
            raise ValueError(
                f"Server {self.server.name} returns no values, so it takes one candidate (best of N picks by value)."
            )
        if not 1 <= self.until_max_chunks <= 50:
            raise ValueError("The chunk cap takes 1 to 50.")

    def label(self) -> str:
        best_of = f" · best of {self.candidates} by value" if self.candidates > 1 else ""
        seeding = " · history seeding" if self.seed_history else ""
        return (
            f"server {self.server.name} ({self.server.address}){best_of} · chunk cap {self.until_max_chunks}{seeding}"
        )


def rig_options(rig: _config.Rig, server: str | None = None, **changes) -> RigOptions:
    """A server's options: its own best of N unless `changes` (candidates, until_max_chunks) say otherwise."""
    chosen = rig.server(server or rig.default_server)
    base = {"candidates": chosen.candidates, "until_max_chunks": rig.until_max_chunks}
    options = RigOptions(server=chosen, **{**base, **{k: v for k, v in changes.items() if v is not None}})
    options.validate(rig)
    return options


def address_on_rig(server: _config.Server) -> str:
    """The address the rig client uses: a forwarded server is on the rig computer's localhost, same port."""
    return f"127.0.0.1:{server.port}" if server.forward else server.address


def client_environment(
    rig: _config.Rig,
    options: RigOptions,
    settings: _settings.Settings,
    *,
    socket: str,
    run_id: str,
    task: str | None,
    harness: str = "ladder",
) -> dict[str, str]:
    """The HARNESS_* variables the rig client reads."""
    rig_checker = settings.checker in rig.client.rig_checkers
    environment = {
        "HARNESS_SOCKET": socket,
        "HARNESS_RUN_ID": run_id,
        "HARNESS_NAME": harness,
        "HARNESS_ROLLOUTS": rig.client.rollouts,
        "HARNESS_SERVERS": json.dumps(
            {s.name: {**dataclasses.asdict(s), "address": address_on_rig(s)} for s in rig.servers}
        ),
        "HARNESS_SERVER": options.server.name,
        "HARNESS_SERVER_ADDRESS": address_on_rig(options.server),
        "HARNESS_CANDIDATES": str(options.candidates),
        "HARNESS_UNTIL_MAX_CHUNKS": str(options.until_max_chunks),
        "HARNESS_SEED_HISTORY": "1" if options.seed_history else "0",
        "HARNESS_CHECKER": settings.checker,
        "HARNESS_RIG_CHECKER": "1" if rig_checker else "0",
        "HARNESS_PLANNER": settings.planner,
        "HARNESS_CHECKER_LAYOUT": rig.camera_descriptions["all"],
    }
    if task is not None:
        environment["HARNESS_TASK"] = task
    if rig.arms is not None:
        environment["HARNESS_ARMS"] = json.dumps(rig.arms.to_json())
    if rig.camera_crops:
        environment["HARNESS_CAMERA_CROPS"] = json.dumps({role: list(w) for role, w in rig.camera_crops.items()})
    if rig.camera_roles:
        environment["HARNESS_CAMERA_ROLES"] = json.dumps(rig.camera_roles)
    if rig.start_pose is not None:
        environment["HARNESS_START_POSE"] = json.dumps(rig.start_pose)
    return environment


def client_command(rig: _config.Rig, mode: str) -> list[str]:
    """The rig client's command line, placeholders filled, with its mode and arguments."""
    return [*rig.client.command_argv(), mode, *rig.client.args]


def client_invocation(
    rig: _config.Rig,
    mode: str,
    environment: dict[str, str],
    *,
    local_socket: str | None,
    remote_socket: str | None,
    interactive: bool,
) -> list[str]:
    """The local argv that runs the client: directly, or over ssh with the planner socket and forwarded servers."""
    command = ["env", *(f"{key}={value}" for key, value in environment.items()), *client_command(rig, mode)]
    if not rig.client.remote:
        return command
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes"]
    if local_socket and remote_socket:
        ssh += ["-R", f"{remote_socket}:{local_socket}"]
    if mode != "reset":
        for port in sorted({server.port for server in rig.servers if server.forward}):
            ssh += ["-R", f"127.0.0.1:{port}:127.0.0.1:{port}"]
    if interactive:
        ssh.append("-t")
    return [*ssh, rig.client.ssh, shlex.join(command)]


# =============================================================================
# One trial


def task_graphs() -> task_graph.GraphStore:
    """The baked task graphs (one file per task) and the lessons of earlier bakes, in the data directory."""
    return task_graph.GraphStore(DATA_HOME / "task_graphs")


def new_run_dir(runs_dir: pathlib.Path) -> pathlib.Path:
    runs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = trial_log.timestamp().replace("-", "").replace(":", "").split(".")[0] + "Z"
    return pathlib.Path(tempfile.mkdtemp(prefix=stamp + "-", dir=runs_dir))


def setup_models(settings: _settings.Settings, rig: _config.Rig) -> None:
    """Check (and start, where an entry says how) every catalog model the trial uses before the robot moves."""
    names = {settings.planner}
    if settings.checker not in rig.client.rig_checkers:
        names.add(settings.checker)
    for name in sorted(name for name in names if name):
        providers.get(name).setup()


def run_trial(
    rig: _config.Rig,
    mode: str,
    options: RigOptions,
    runs_dir: pathlib.Path,
    *,
    task: str | None,
    harness: str = "ladder",
) -> int:
    """Run one trial (mode live) or a homing (mode reset); returns the client's exit status."""
    settings = _settings.current()
    run_dir = new_run_dir(runs_dir)
    print(f"Trial files  {run_dir}", flush=True)
    rollout = f"{rig.client.rollouts}/{harness}/{run_dir.name}" if rig.client.rollouts else None
    trial_log.save_json(
        run_dir / "run.json",
        {
            **broker.settings_record(settings),
            "rig": rig.name,
            "robot": rig.robot,
            "mode": mode,
            "harness": harness,
            "instruction": task,
            "started": trial_log.timestamp(),
            "rig_host": rig.client.ssh or "local",
            "rig_rollout": rollout,
            "rig_server": options.server.name,
            "rig_server_address": options.server.address,
            "rig_n": options.candidates,
            "rig_chunks": options.until_max_chunks,
            "rig_seed": "on" if options.seed_history else "off",
            # The rig file's crops; a client that reports the crops it uses (policy_crops) overrides them.
            "camera_crops": rig.camera_crops,
        },
    )
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if mode == "reset":
        environment = client_environment(rig, options, settings, socket="", run_id=run_dir.name, task=task,
                                         harness=harness)  # fmt: skip
        argv = client_invocation(rig, "reset", environment, local_socket=None, remote_socket=None,
                                 interactive=interactive)  # fmt: skip
        returncode = subprocess.run(argv, check=False).returncode
        trial_log.save_json(run_dir / "exit.json", {"finished": trial_log.timestamp(), "returncode": returncode})
        return returncode
    print(f"Settings  {settings.label()} · {options.label()}", flush=True)
    try:
        # An end-to-end policy reads the task alone: no planner or checker model runs, so none is set up.
        if not options.server.end_to_end:
            setup_models(settings, rig)
    except Exception as error:
        trial_log.save_json(
            run_dir / "exit.json", {"finished": trial_log.timestamp(), "returncode": 1, "error": str(error)}
        )
        print(f"Model setup failed: {error}", flush=True)
        return 1
    if rollout:
        print(f"Robot artifacts  {rig.client.ssh + ':' if rig.client.ssh else ''}{rollout}", flush=True)
    # Unix socket paths have a short byte limit. A job's TMPDIR alone can exceed it.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="planner-harness-") as temp:
        local_socket = str(pathlib.Path(temp) / "planner.sock")
        remote_socket = f"/tmp/planner-harness-{uuid.uuid4().hex}.sock" if rig.client.remote else local_socket
        state = broker.TrialState(run_dir, task_graphs())
        with broker.BrokerServer(local_socket, state) as server:
            threading.Thread(target=server.serve_forever, name="broker", daemon=True).start()
            environment = client_environment(rig, options, settings, socket=remote_socket, run_id=run_dir.name,
                                             task=task, harness=harness)  # fmt: skip
            argv = client_invocation(rig, "live", environment, local_socket=local_socket, remote_socket=remote_socket,
                                     interactive=interactive)  # fmt: skip
            try:
                returncode = subprocess.run(argv, check=False).returncode
            finally:
                server.shutdown()
                if rig.client.remote:
                    remove = ["ssh", "-o", "BatchMode=yes", rig.client.ssh, "rm -f -- " + shlex.quote(remote_socket)]
                    subprocess.run(remove, check=False)
    trial_log.save_json(run_dir / "exit.json", {"finished": trial_log.timestamp(), "returncode": returncode})
    return returncode


def run_setup(rig: _config.Rig, options: RigOptions, settings: _settings.Settings) -> int:
    """The rig client's setup mode (the console's Setup page): checks, camera and arm streams, the arm test. No planner
    and no trial files."""
    environment = client_environment(rig, options, settings, socket="", run_id="setup", task=None, harness="setup")
    argv = client_invocation(rig, "setup", environment, local_socket=None, remote_socket=None,
                             interactive=sys.stdin.isatty() and sys.stdout.isatty())  # fmt: skip
    return subprocess.run(argv, check=False).returncode


# =============================================================================
# The terminal menu

MENU_HELP = """Type a task in your own words, or a preset's number. Other commands:
  presets                 list the rig's preset tasks
  models                  list the model catalog
  s | settings            show the settings
  set NAME VALUE          planner, effort, checker, until, fail_check, show_checks, now_only, steps (planner
                          side); server, n, chunks (rig side)
  r | reset               home the arms
  exit                    close the launcher"""


def _print_settings(options: RigOptions) -> None:
    print(f"{_settings.current().label()} · {options.label()}", flush=True)


def _menu_set(rig: _config.Rig, options: RigOptions, name: str, value: str) -> RigOptions:
    """Apply one `set NAME VALUE` from the menu; raises ValueError for a refused value."""
    if name == "server":
        return rig_options(rig, value, until_max_chunks=options.until_max_chunks)
    rig_fields = {"n": "candidates", "chunks": "until_max_chunks"}
    if name in rig_fields:
        new = dataclasses.replace(options, **{rig_fields[name]: int(value)})
        new.validate(rig)
        return new
    planner_name = broker.LEGACY_SETTING_NAMES.get(name, name)
    if planner_name == "checker" and value in _settings.RIG_CHECKERS and value not in rig.client.rig_checkers:
        raise ValueError(f"The {rig.name} rig has no {value} checker.")
    _settings.update({planner_name: value}, providers.catalog())
    return options


def menu(rig: _config.Rig, options: RigOptions, runs_dir: pathlib.Path, harness: str) -> int:
    history = DATA_HOME / "task_history"
    history.parent.mkdir(parents=True, exist_ok=True)
    history.touch(mode=0o600, exist_ok=True)
    readline.read_history_file(history)
    readline.set_auto_history(False)
    print(
        f"Planner harness on the {rig.name} rig ({rig.robot}). {len(rig.presets)} preset tasks; `help` lists commands."
    )
    _print_settings(options)
    while True:
        try:
            text = input("Task> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        words = text.split()
        if not text:
            continue
        if text == "exit":
            return 0
        if text == "help":
            print(MENU_HELP)
            continue
        if text == "presets":
            for number, preset in enumerate(rig.presets):
                print(f"  {number:>3}  {preset}")
            continue
        if text == "models":
            for name, provider in providers.catalog().items():
                print(f"  {name:<22} {provider.describe()}")
            continue
        if text in ("s", "settings"):
            _print_settings(options)
            continue
        if words[0] == "set":
            if len(words) != 3:
                print("Use: set NAME VALUE (help lists the names)")
                continue
            try:
                options = _menu_set(rig, options, words[1], words[2])
            except (ValueError, TypeError) as error:
                print(f"Refused: {error}")
                continue
            _print_settings(options)
            continue
        if text in ("r", "reset"):
            try:
                run_trial(rig, "reset", options, runs_dir, task=None, harness=harness)
            except KeyboardInterrupt:
                print("Reset interrupted.")
            continue
        if text.isascii() and text.isdecimal():
            if int(text) >= len(rig.presets):
                print(f"Choose a preset from 0 to {len(rig.presets) - 1}, or type a task.")
                continue
            text = rig.presets[int(text)]
        readline.add_history(text)
        readline.append_history_file(1, history)
        print(f"Starting trial for: {text}", flush=True)
        try:
            returncode = run_trial(rig, "live", options, runs_dir, task=text, harness=harness)
            print(f"Trial closed (status {returncode}).", flush=True)
        except KeyboardInterrupt:
            print("Trial interrupted.", flush=True)


# =============================================================================
# Entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=MODES, default="menu")
    parser.add_argument("--rig", required=True, type=pathlib.Path, help="The rig file (see rigs/example.json).")
    parser.add_argument("--models", type=pathlib.Path, default=PACKAGE_DIR / "models.json", help="The model catalog.")
    parser.add_argument("--index-dir", type=pathlib.Path, default=DATA_HOME / "indexes",
                        help="Where flora.sqlite and argus.sqlite are (build_step_index.py); search tools need them.")  # fmt: skip
    parser.add_argument("--runs-dir", type=pathlib.Path, default=DATA_HOME / "runs", help="Where trial files go.")
    parser.add_argument("--task", help="The task (live mode); the console and menu pass it.")
    parser.add_argument("--harness-name", default="ladder", help="The harness name in rollout paths.")
    planner = parser.add_argument_group("planner side (catalog names)")
    planner.add_argument("--planner")
    planner.add_argument("--effort", help="The planner's effort (the model's catalog entry lists its efforts).")
    planner.add_argument("--checker", help="The until/failure checker: a catalog name or one of the rig's checkers.")
    planner.add_argument("--until", choices=ON_OFF)
    planner.add_argument("--fail-check", choices=ON_OFF)
    planner.add_argument("--show-checks", choices=ON_OFF)
    planner.add_argument("--now-only", choices=ON_OFF)
    planner.add_argument("--steps", choices=_settings.STEP_MODES)
    planner.add_argument("--graph", choices=ON_OFF, help="Run each episode from its task's baked task graph.")
    planner.add_argument("--instructions", default="", help="The operator's standing instructions for the planner.")
    rig_side = parser.add_argument_group("rig side")
    rig_side.add_argument("--server", help="A server name from the rig file, or HOST:PORT.")
    rig_side.add_argument("--candidates", type=int, help="Best of N, picked by value (default: the server's).")
    rig_side.add_argument("--chunks", type=int, help="PolicyUntil's chunk cap (default: the rig's).")
    rig_side.add_argument("--seed-history", choices=ON_OFF, default="off",
                          help="Seed each episode's history with the client's sweep before its first request.")  # fmt: skip
    return parser


def initial_settings(args: argparse.Namespace, rig: _config.Rig) -> _settings.Settings:
    defaults = providers.defaults()
    switches = {
        name: getattr(args, name) == "on"
        for name in ("until", "fail_check", "show_checks", "now_only", "graph")
        if getattr(args, name) is not None
    }
    settings = _settings.Settings(
        planner=args.planner or rig.planner or defaults.get("planner", ""),
        checker=args.checker or rig.checker or defaults.get("checker", ""),
        planner_effort=args.effort or defaults.get("effort", "low"),
        steps=args.steps or "flora",
        instructions=args.instructions,
        **switches,
    )
    allowed_rig_checkers = rig.client.rig_checkers
    if settings.checker in _settings.RIG_CHECKERS and settings.checker not in allowed_rig_checkers:
        raise ValueError(f"The {rig.name} rig has no {settings.checker} checker.")
    settings.validate(providers.catalog())
    return settings


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rig = _config.load_rig(args.rig)
    providers.load_catalog(args.models)
    search.configure(args.index_dir)
    guide.configure(rig.robot, rig.description, rig.camera_descriptions)
    _settings.replace(initial_settings(args, rig))
    options = rig_options(
        rig, args.server, candidates=args.candidates, until_max_chunks=args.chunks,
        seed_history=args.seed_history == "on",
    )  # fmt: skip
    if args.mode == "menu":
        if not sys.stdin.isatty():
            raise SystemExit("The menu needs a terminal; use `live --task ...` from scripts and the console.")
        return menu(rig, options, args.runs_dir, args.harness_name)
    if args.mode == "setup":
        return run_setup(rig, options, _settings.current())
    task = args.task or os.environ.get("HARNESS_TASK")
    if args.mode == "live" and not task:
        raise SystemExit("live needs --task.")
    return run_trial(rig, args.mode, options, args.runs_dir, task=task, harness=args.harness_name)


if __name__ == "__main__":
    raise SystemExit(main())
