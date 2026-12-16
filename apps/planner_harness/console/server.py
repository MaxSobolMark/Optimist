"""The planner harness console: a web page to start, drive and watch planner trials on one rig.

    python -m apps.planner_harness.console.server --rig apps/planner_harness/rigs/example.json --port 7920

Open http://127.0.0.1:7920/. The page lists the rig's trials (the launcher's runs directory) and, for the one you pick,
what the planner sees and decides: its reasoning, the commands it sends, the until checks, the candidates' values and
imagined futures, and the chunk that ran. Its session panel starts a trial with the page's settings (planner, checker,
policy server, best of N, ...), types the client's console keys for you, and on rigs whose client takes them, changes
settings mid-trial. Debug pairs chosen futures with recorded execution after an episode ends. On SSH rigs,
the robot computer's `python3` must be able to import OpenCV and NumPy to extract individual video frames.

A rig driven by the generic rig client opens on Setup until its cameras, crops and arms are confirmed there (the
setup checks run first; `preflight/`). Anyone who can reach the page may watch. Only a browser on this computer (127.0.0.1) may start or drive a session,
since that moves the robot, or, with `--control-password-file`, a browser that has given that password:

    python -m apps.planner_harness.console.server --hash-control-password > ~/.config/planner_harness/password
"""

import argparse
import contextlib
import hashlib
import hmac
from http import cookies as http_cookies
from http import server as http_server
import json
import logging
import pathlib
import secrets
import subprocess
import threading
import time
from typing import Any
import urllib.parse
import zipfile

from apps.planner_harness import aspire_skills as _skills
from apps.planner_harness import config as _config
from apps.planner_harness import launcher as _launcher
from apps.planner_harness.console import sources as _sources

logger = logging.getLogger("planner_harness.console")
_PAGE = pathlib.Path(__file__).with_name("index.html")
# One training-data camera tile per dataset and camera (`<dataset>_<role>.jpg`), as the policy saw it under the mean
# training crop, for the Setup page's crop step: MolmoYAM episode 13004 and ABC-130k episode 31242.
_REFERENCE_FRAMES = pathlib.Path(__file__).with_name("reference_frames")
_CONTROL_COOKIE = "planner_harness_control"
_CONTROL_COOKIE_MAX_AGE_S = 30 * 24 * 3600
_PBKDF2_ITERATIONS = 600_000
_MAX_POST_BYTES = 1_000_000


def hash_control_password(password: str) -> str:
    """The line a control password file holds: `pbkdf2_sha256$<iterations>$<salt hex>$<hash hex>`."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


class ControlPassword:
    """Lets browsers off this computer drive sessions once they give the password: a correct one gets a cookie derived
    from the stored hash, so it survives console restarts and stops working when the password changes."""

    def __init__(self, path: pathlib.Path) -> None:
        line = pathlib.Path(path).expanduser().read_text().strip()
        scheme, iterations, salt, digest = line.split("$")
        if scheme != "pbkdf2_sha256":
            raise ValueError(f"{path}: unknown password scheme {scheme!r}; write it with --hash-control-password.")
        self._iterations, self._salt, self._digest = int(iterations), bytes.fromhex(salt), bytes.fromhex(digest)
        self.token = hmac.new(self._digest, b"planner-harness-control-v1", hashlib.sha256).hexdigest()

    def check(self, password: str) -> bool:
        attempt = hashlib.pbkdf2_hmac("sha256", password.encode(), self._salt, self._iterations)
        return hmac.compare_digest(attempt, self._digest)

    def has_token(self, cookie_header: str | None) -> bool:
        jar = http_cookies.SimpleCookie()
        with contextlib.suppress(http_cookies.CookieError):
            jar.load(cookie_header or "")
        morsel = jar.get(_CONTROL_COOKIE)
        return morsel is not None and hmac.compare_digest(morsel.value, self.token)


def make_handler(
    watch: _sources.RunWatch,
    session: _sources.Session | None = None,
    control_password: ControlPassword | None = None,
) -> type[http_server.BaseHTTPRequestHandler]:
    """The console's HTTP API: the page, each trial's summary and pictures, and the session controls."""
    # Wrong passwords are answered slowly, one at a time, to make guessing impractical.
    login_lock = threading.Lock()
    frames = {path.name: path for path in _REFERENCE_FRAMES.glob("*.jpg")}

    class Handler(http_server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _reply(self, status: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, body: Any, status: int = 200, headers: dict[str, str] | None = None) -> None:
            self._reply(status, json.dumps(body).encode(), "application/json", headers)

        def _binary(self, data: bytes | None, content_type: str) -> None:
            if data is None:
                self._reply(404, b"not found", "text/plain")
            else:
                self._reply(200, data, content_type)

        def do_GET(self) -> None:
            url = urllib.parse.urlparse(self.path)
            query = {key: values[0] for key, values in urllib.parse.parse_qs(url.query).items()}
            run = query.get("run") or None
            try:
                if url.path == "/":
                    self._reply(200, _PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/calibration-board.pdf":
                    board = None if session is None else session.calibration_board()
                    self._binary(None if board is None else board.read_bytes(), "application/pdf")
                elif url.path.startswith("/reference_frames/"):
                    frame = frames.get(url.path.removeprefix("/reference_frames/"))
                    self._binary(None if frame is None else frame.read_bytes(), "image/jpeg")
                elif url.path == "/api/agent/state":
                    self._json(watch.snapshot(run))
                elif url.path == "/api/agent/turns":
                    self._json(watch.planner_turns(run, int(query["request"])))
                elif url.path == "/api/agent/session":
                    body = {
                        "available": session is not None,
                        "control": self._control(),
                        "password": control_password is not None,
                    }
                    if session is not None:
                        body.update(state=session.state(), options=session.options(), reference_frames=sorted(frames))
                    self._json(body)
                elif url.path == "/api/agent/grades":
                    if session is None:
                        raise RuntimeError("This console has no session control.")
                    self._json(session.grades(query["run"]))
                elif url.path == "/api/agent/tasks":
                    if session is None:
                        raise RuntimeError("This console has no session control.")
                    self._json({"tasks": session.tasks.tasks()})
                elif url.path == "/api/agent/task":
                    if session is None:
                        raise RuntimeError("This console has no session control.")
                    self._json(session.tasks.view(query["task"]))
                elif url.path == "/api/agent/setup/frame":
                    self._binary(None if session is None else session.setup_frame(query["role"]), "image/jpeg")
                elif url.path == "/api/agent/exchange":
                    self._json(watch.turn_exchange(run, int(query["request"]), query["turn"]))
                elif url.path == "/api/agent/turn_file":
                    image = int(query["image"]) if "image" in query else None
                    found = watch.turn_file(run, int(query["request"]), query["turn"], query.get("name"), image)
                    if found is None:
                        self._reply(404, b"not found", "text/plain")
                    else:
                        self._reply(200, *found)
                elif url.path == "/api/agent/latency":
                    episode = int(query["episode"]) if query.get("episode") else None
                    self._json(watch.latency(run, episode))
                elif url.path == "/api/agent/aspire_call":
                    self._json(watch.aspire_call(run, int(query["request"])))
                elif url.path == "/api/agent/aspire_file":
                    found = watch.aspire_file(run, int(query["request"]), query["name"])
                    if found is None:
                        self._reply(404, b"not found", "text/plain")
                    else:
                        self._reply(200, *found)
                elif url.path == "/api/agent/aspire_narration":
                    self._json(watch.aspire_narration(run))
                elif url.path == "/api/agent/lineages":
                    self._json({"lineages": _skills.catalog(harness=query.get("harness") or None)})
                elif url.path == "/api/agent/lineage_version":
                    self._json(_skills.view(_skills.SKILLS_HOME, query["lineage"], int(query["version"])))
                elif url.path == "/api/agent/views":
                    self._json(watch.views(run, int(query["request"])))
                elif url.path == "/api/agent/image":
                    self._binary(watch.observation_image(run, int(query["request"]), query["role"]), "image/jpeg")
                elif url.path == "/api/agent/policy_tile":
                    self._binary(watch.policy_tile(run, int(query["request"]), query["role"]), "image/png")
                elif url.path == "/api/agent/future":
                    strip = watch.future_strip(run, int(query["request"]), int(query["candidate"]))
                    self._binary(strip, "image/jpeg")
                elif url.path == "/api/agent/debug":
                    try:
                        plan = int(query["plan"]) if "plan" in query else None
                        self._json(watch.debug(query["run"], int(query["episode"]), plan))
                    except (KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
                        self._json({"ok": False, "message": str(error)}, 400)
                else:
                    self._reply(404, b"not found", "text/plain")
            except (KeyError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                self._json({"ok": False, "message": str(error)}, 404)

        def _local(self) -> bool:
            return self.client_address[0] in ("127.0.0.1", "::1")

        def _control(self) -> bool:
            if self._local():
                return True
            return control_password is not None and control_password.has_token(self.headers.get("Cookie"))

        def _login(self, password: str) -> None:
            if control_password is None:
                raise RuntimeError("This console takes no password: drive it from a browser on its computer.")
            with login_lock:
                if not control_password.check(password):
                    logger.warning("Wrong control password from %s.", self.client_address[0])
                    time.sleep(2)
                    raise RuntimeError("Wrong password.")
            logger.info("Control unlocked for %s.", self.client_address[0])
            cookie = (
                f"{_CONTROL_COOKIE}={control_password.token}; Max-Age={_CONTROL_COOKIE_MAX_AGE_S}; Path=/; "
                "HttpOnly; SameSite=Strict"
            )
            self._json({"ok": True, "message": "Controls unlocked."}, headers={"Set-Cookie": cookie})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            try:
                if session is None:
                    raise RuntimeError("This console has no session control.")
                length = int(self.headers.get("Content-Length") or 0)
                if length > _MAX_POST_BYTES:
                    raise ValueError("Request too large.")
                body = json.loads(self.rfile.read(length) or b"{}")
                if path == "/api/agent/login":
                    self._login(str(body.get("password", "")))
                    return
                if not self._control():
                    raise RuntimeError(
                        "Sessions move the robot: unlock the controls with the password, or use a browser on the "
                        "console's computer."
                        if control_password is not None
                        else "Sessions move the robot: drive them from a browser on the console's computer."
                    )
                if path == "/api/agent/session/start":
                    message = session.start(body.get("settings") or {})
                elif path == "/api/agent/session/send":
                    message = session.send(str(body.get("command", "")), str(body.get("text", "")))
                elif path == "/api/agent/rubric":
                    message = session.save_rubric(str(body.get("task", "")), body.get("stages"))
                elif path == "/api/agent/grades":
                    stage = body.get("stage")
                    message = session.regrade(
                        str(body.get("run", "")),
                        int(body["episode"]),
                        None if stage is None else int(stage),
                        str(body.get("outcome", "")),
                    )
                elif path == "/api/agent/task/bake":
                    episodes = [str(episode) for episode in body.get("episodes") or []]
                    message = session.tasks.start_bake(str(body.get("task", "")), str(body.get("source", "")), episodes)
                elif path == "/api/agent/task/references":
                    limit = body.get("limit")
                    message = session.tasks.start_references(str(body.get("task", "")),
                                                             None if limit is None else int(limit))  # fmt: skip
                elif path == "/api/agent/setup/start":
                    message = session.start_setup()
                elif path == "/api/agent/setup/confirm":
                    message = session.setup_confirm(str(body.get("item", "")), body.get("answers"))
                elif path == "/api/agent/setup/crops":
                    message = session.setup_crops(dict(body["crops"]))
                elif path == "/api/agent/setup/start_pose":
                    pose = body.get("pose")
                    message = session.setup_start_pose(None if pose is None else [float(v) for v in pose])
                elif path == "/api/agent/setup/swap":
                    message = session.setup_swap(str(body.get("first", "")), str(body.get("second", "")))
                else:
                    self._reply(404, b"not found", "text/plain")
                    return
                self._json({"ok": True, "message": message})
            except (KeyError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                self._json({"ok": False, "message": str(error)})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rig", type=pathlib.Path, help="The rig file (rigs/*.json).")
    parser.add_argument("--models", type=pathlib.Path, default=_launcher.PACKAGE_DIR / "models.json")
    parser.add_argument("--runs-dir", type=pathlib.Path, default=_launcher.DATA_HOME / "runs")
    parser.add_argument("--index-dir", type=pathlib.Path, default=_launcher.DATA_HOME / "indexes")
    parser.add_argument(
        "--watch-only",
        action="store_true",
        help="Only show trials: no session panel (for sharing the page while trials run from a terminal).",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Listen address. Sessions are driven only from this computer unless "
        "--control-password-file is given."
    )  # fmt: skip
    parser.add_argument("--port", type=int, default=7920)
    parser.add_argument(
        "--control-password-file",
        type=pathlib.Path,
        default=None,
        help="Let browsers off this computer drive sessions after giving this password (the file holds its hash, "
        "written with --hash-control-password).",
    )
    parser.add_argument(
        "--hash-control-password",
        action="store_true",
        help="Read a password on stdin, print the line for --control-password-file, and exit.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.hash_control_password:
        print(hash_control_password(input().strip()))
        return
    if args.rig is None:
        raise SystemExit("--rig is required (a file in apps/planner_harness/rigs/).")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    rig = _config.load_rig(args.rig)
    watch = _sources.RunWatch(args.runs_dir, _sources.RigFiles(rig.client.ssh or "local"))
    session = None if args.watch_only else _sources.Session(args.rig, args.models, args.runs_dir, args.index_dir)
    control_password = None
    if args.control_password_file is not None:
        if session is None:
            raise SystemExit("--control-password-file needs session control (drop --watch-only).")
        control_password = ControlPassword(args.control_password_file)
    httpd = http_server.ThreadingHTTPServer((args.host, args.port), make_handler(watch, session, control_password))
    logger.info("Planner harness console for the %s rig on http://%s:%d/", rig.name, args.host, args.port)
    if session is not None and session.uploads is not None:
        session.uploads.start()
        logger.info("Uploading finished trials to %s and %s.", rig.uploads.planner, rig.uploads.rollouts)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if session is not None:
            session.stop()


if __name__ == "__main__":
    main()
