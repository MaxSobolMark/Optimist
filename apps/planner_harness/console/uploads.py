"""Copying finished trials to Google Cloud Storage.

A trial lives in two places: the launcher's run directory on this computer (`run.json`, `events.jsonl`, each request's
pictures and model turns, the console's `transcript.log` of everything the trial printed) and the rig client's rollout
directory on the rig computer (recordings, episodes, review videos). Once a trial has ended, `Uploader` copies the run
directory file by file to `<planner>/<run>/` and streams the rollout directory from the rig computer as one tar to
`<rollouts>/<run>.tar`, never staging it on disk here. The tar is checked against GCS's md5 of the object and against
the rig computer's file count. Nothing is deleted anywhere.

The rig side waits for the trial's review videos to finish rendering and reads at the lowest CPU and disk priority, so
a trial started meanwhile is not slowed. Labels and grades changed after an upload go up on their own, as
`<rollouts>/<run>.labels/<path in the rollout>`, newer than the tar's copies.

Each run's progress is in its `upload.json` (`state`: uploading, uploaded or failed). The worker takes runs as the
console finishes them and, every half hour and when it starts, every finished trial of this rig not yet uploaded,
which retries failed uploads.
"""

import base64
import binascii
import datetime as dt
import hashlib
import json
import logging
import pathlib
import posixpath
import queue
import shlex
import subprocess
import threading
import time
from typing import IO, Any

from apps.planner_harness import config as _config

logger = logging.getLogger("planner_harness.console.uploads")

UPLOAD_FILE = "upload.json"
TRANSCRIPT_FILE = "transcript.log"
UPLOADING, UPLOADED, FAILED = "uploading", "uploaded", "failed"
# How long the rig side waits for the trial's review videos to finish rendering before the upload is retried later.
RENDER_WAIT_S = 1800.0
RENDER_POLL_S = 15.0
SWEEP_EVERY_S = 1800.0
# A gcloud call other than the tar stream (the run directory's rsync is the longest).
GCLOUD_TIMEOUT_S = 3600.0
RIG_COMMAND_TIMEOUT_S = 120.0
_CHUNK_BYTES = 1 << 20


class UploadError(RuntimeError):
    pass


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def render_pattern(rollout: str) -> str:
    """The `pgrep -f` pattern of a running review render of `rollout`: the rig client's and the ASPIRE recorder's
    detached renders both name the rollout directory right after `rig_client.recording`. The bracket keeps pgrep from
    matching the shell that runs it."""
    return f"rig_client[.]recording {rollout}"


def read_status(run_dir: pathlib.Path) -> dict[str, Any] | None:
    """A run's `upload.json`, or None before its first upload."""
    try:
        return json.loads((pathlib.Path(run_dir) / UPLOAD_FILE).read_text())
    except (OSError, json.JSONDecodeError):
        return None


class Uploader:
    """Uploads one trial at a time on a background thread (`start`); `upload` does one run in the caller's thread.

    `rig_host` is the rig computer as `run.json`'s `rig_host` names it (an ssh host, or "local" for this computer);
    trials of other rig computers are left alone."""

    def __init__(
        self,
        spec: _config.Uploads,
        runs_dir: pathlib.Path,
        rig_host: str,
        *,
        gcloud: str = "gcloud",
        render_wait_s: float = RENDER_WAIT_S,
        render_poll_s: float = RENDER_POLL_S,
    ) -> None:
        self.spec = spec
        self.runs_dir = pathlib.Path(runs_dir).expanduser()
        self.rig_host = rig_host
        self._gcloud_path = gcloud
        self._render_wait_s = render_wait_s
        self._render_poll_s = render_poll_s
        self._queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- worker

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, name="uploads", daemon=True)
            self._thread.start()

    def request(self, run_name: str) -> None:
        """Upload a trial that has just ended."""
        self._queue.put(("run", run_name))

    def request_labels(self, run_name: str, files: dict[str, bytes]) -> None:
        """Upload episode files rewritten after the trial ({path inside the rollout directory: contents})."""
        self._queue.put(("labels", run_name, files))

    def _work(self) -> None:
        next_sweep = 0.0
        while True:
            try:
                item = self._queue.get(timeout=max(0.0, next_sweep - time.monotonic()))
            except queue.Empty:
                item = ("sweep",)
            try:
                if item[0] == "sweep":
                    next_sweep = time.monotonic() + SWEEP_EVERY_S
                    for name in self.pending():
                        self._upload_logged(name)
                elif item[0] == "run":
                    self._upload_logged(item[1])
                else:
                    self.upload_labels(item[1], item[2])
            except Exception:
                logger.exception("Upload work %s failed.", item[:2])

    def _upload_logged(self, run_name: str) -> None:
        status = read_status(self.runs_dir / run_name) or {}
        if status.get("state") == UPLOADED:
            return
        logger.info("Uploading trial %s.", run_name)
        record = self.upload(run_name)
        if record["state"] == UPLOADED:
            logger.info("Uploaded trial %s.", run_name)
        else:
            logger.warning("Upload of trial %s failed: %s", run_name, record.get("error"))

    def pending(self) -> list[str]:
        """This rig's finished trials not yet uploaded, oldest first."""
        names = []
        if not self.runs_dir.is_dir():
            return names
        for run_dir in sorted(self.runs_dir.iterdir()):
            info = _read_json(run_dir / "run.json")
            if (
                info is not None
                and info.get("rig_host") == self.rig_host
                and (run_dir / "exit.json").is_file()
                and (read_status(run_dir) or {}).get("state") != UPLOADED
            ):
                names.append(run_dir.name)
        return names

    # ---------------------------------------------------------------- upload

    def upload(self, run_name: str) -> dict[str, Any]:
        """Upload one finished trial and return its `upload.json` record; a failure is recorded there, not raised."""
        run_dir = self._run_dir(run_name)
        info = _read_json(run_dir / "run.json")
        if info is None:
            raise UploadError(f"Trial {run_name} has no run.json.")
        if not (run_dir / "exit.json").is_file():
            raise UploadError(f"Trial {run_name} has not ended.")
        record: dict[str, Any] = {"state": UPLOADING, "started": _now(), "planner": None, "rollout": None}
        _save_json(run_dir / UPLOAD_FILE, record)
        try:
            record["planner"] = self._upload_planner(run_dir)
            record["rollout"] = self._upload_rollout(run_name, info)
            if info.get("harness", "").startswith("aspire") and record["rollout"]["state"] in {"missing", "none"}:
                raise UploadError(record["rollout"]["note"])
            record["state"] = UPLOADED
        except (UploadError, OSError, subprocess.SubprocessError) as error:
            record.update(state=FAILED, error=str(error)[-800:])
        record["finished"] = _now()
        _save_json(run_dir / UPLOAD_FILE, record)
        return record

    def _upload_planner(self, run_dir: pathlib.Path) -> dict[str, Any]:
        destination = f"{self.spec.planner}/{run_dir.name}"
        files = [path for path in run_dir.rglob("*") if path.is_file() and path != run_dir / UPLOAD_FILE]
        self._gcloud("storage", "rsync", "--recursive", "--exclude", r"^upload\.json$", str(run_dir), destination)
        listed = [line for line in self._gcloud("storage", "ls", f"{destination}/**").splitlines() if line.strip()]
        if len(listed) != len(files):
            raise UploadError(f"{destination} holds {len(listed)} files after the copy; the run has {len(files)}.")
        return {"url": destination + "/", "files": len(files), "bytes": sum(path.stat().st_size for path in files)}

    def _upload_rollout(self, run_name: str, info: dict[str, Any]) -> dict[str, Any]:
        rollout = str(info.get("rig_rollout") or "").rstrip("/")
        if not rollout:
            return {"state": "none", "note": "The trial recorded no rollout directory."}
        if info.get("rig_host") != self.rig_host:
            raise UploadError(f"Trial {run_name} ran on {info.get('rig_host')}, not {self.rig_host}.")
        destination = f"{self.spec.rollouts}/{run_name}.tar"
        if self._rig(f"test -d {shlex.quote(rollout)} && echo yes || echo no").strip() != "yes":
            md5 = self._object_md5(destination)
            if md5 is not None:
                return {"state": "already in GCS", "url": destination, "md5": md5}
            return {"state": "missing", "note": f"{rollout} is gone from the rig computer and {destination} is absent."}
        self._wait_for_renders(rollout)
        expected = int(self._rig(f"find {shlex.quote(rollout)} ! -type d | wc -l").strip())
        parent, name = posixpath.split(rollout)
        md5, size, files = self._stream_tar(parent or "/", name, destination)
        remote_md5 = self._object_md5(destination)
        if remote_md5 != md5:
            raise UploadError(f"{destination}: GCS has md5 {remote_md5}, the stream had {md5}.")
        if files != expected:
            raise UploadError(f"{destination}: the tar holds {files} files; {rollout} has {expected}.")
        return {"state": UPLOADED, "url": destination, "md5": md5, "bytes": size, "files": files}

    def _wait_for_renders(self, rollout: str) -> None:
        """Wait while the rig client's review renders of this rollout run (their command lines name the directory)."""
        pattern = shlex.quote(render_pattern(rollout))
        deadline = time.monotonic() + self._render_wait_s
        while self._rig(f"pgrep -f -- {pattern} >/dev/null && echo busy || echo idle").strip() == "busy":
            if time.monotonic() > deadline:
                raise UploadError(f"Review videos of {rollout} were still rendering after {self._render_wait_s:.0f} s.")
            time.sleep(self._render_poll_s)

    def _stream_tar(self, parent: str, name: str, destination: str) -> tuple[str, int, int]:
        """Tar `parent/name` on the rig computer into `destination`: the stream's md5, its size and its file count."""
        command = f"cd {shlex.quote(parent)} && exec nice -n 19 ionice -c 3 tar -cvf - {shlex.quote(name)}"
        tar = subprocess.Popen(self._rig_argv(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        upload = subprocess.Popen(
            self._gcloud_argv("storage", "cp", "-", destination),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert tar.stdout is not None
        assert tar.stderr is not None
        assert upload.stdin is not None
        assert upload.stderr is not None
        # GNU tar lists each member on stderr when the archive goes to stdout; its warnings start with "tar: ".
        tar_lines: list[str] = []
        upload_lines: list[str] = []
        readers = [_drain(tar.stderr, tar_lines), _drain(upload.stderr, upload_lines)]
        digest, size = hashlib.md5(), 0
        try:
            while chunk := tar.stdout.read(_CHUNK_BYTES):
                digest.update(chunk)
                size += len(chunk)
                upload.stdin.write(chunk)
            upload.stdin.close()
        except BrokenPipeError:
            tar.kill()
        except BaseException:
            tar.kill()
            upload.kill()
            raise
        tar_code, upload_code = tar.wait(), upload.wait()
        for reader in readers:
            reader.join(timeout=30)
        if tar_code != 0:
            problems = [line for line in tar_lines if line.startswith(("tar: ", "ssh: "))] or tar_lines
            raise UploadError(f"tar on the rig computer failed ({tar_code}): {' | '.join(problems[-5:])}")
        if upload_code != 0:
            raise UploadError(
                f"gcloud storage cp to {destination} failed ({upload_code}): {' | '.join(upload_lines[-5:])}"
            )
        files = sum(1 for line in tar_lines if line and not line.startswith("tar: ") and not line.endswith("/"))
        return digest.hexdigest(), size, files

    def upload_labels(self, run_name: str, files: dict[str, bytes]) -> None:
        """Copy episode files rewritten after the trial next to its tar, and note them in `upload.json`."""
        run_dir = self._run_dir(run_name)
        uploaded = {}
        for relative, data in files.items():
            if relative.startswith("/") or ".." in pathlib.PurePosixPath(relative).parts:
                raise UploadError(f"{relative!r} is not a path inside the rollout directory.")
            self._gcloud("storage", "cp", "-", f"{self.spec.rollouts}/{run_name}.labels/{relative}", stdin=data)
            uploaded[relative] = _now()
        record = read_status(run_dir) or {}
        record["labels"] = {**record.get("labels", {}), **uploaded}
        _save_json(run_dir / UPLOAD_FILE, record)

    # --------------------------------------------------------------- helpers

    def _run_dir(self, run_name: str) -> pathlib.Path:
        if not run_name or pathlib.Path(run_name).name != run_name:
            raise UploadError(f"No trial {run_name!r}.")
        return self.runs_dir / run_name

    def _gcloud_argv(self, *args: str) -> list[str]:
        if not self.spec.gcloud_env:
            return [self._gcloud_path, *args]
        env_file = str(pathlib.Path(self.spec.gcloud_env).expanduser())
        return ["bash", "-c", 'source "$0" && exec "$@"', env_file, self._gcloud_path, *args]

    def _gcloud(self, *args: str, stdin: bytes | None = None) -> str:
        result = subprocess.run(
            self._gcloud_argv(*args), input=stdin, capture_output=True, timeout=GCLOUD_TIMEOUT_S, check=False
        )
        if result.returncode != 0:
            raise UploadError(
                f"gcloud {' '.join(args[:2])} failed ({result.returncode}): {result.stderr.decode()[-400:]}"
            )
        return result.stdout.decode()

    def _object_md5(self, url: str) -> str | None:
        """The hex md5 GCS holds for an object, or None when it does not exist."""
        try:
            value = self._gcloud("storage", "objects", "describe", url, "--format=value(md5_hash)").strip()
        except UploadError:
            return None
        try:
            return base64.b64decode(value, validate=True).hex() if value else None
        except binascii.Error as error:
            raise UploadError(f"{url}: unreadable md5 {value!r}.") from error

    def _rig_argv(self, command: str) -> list[str]:
        if self.rig_host == "local":
            return ["bash", "-c", command]
        return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", self.rig_host, command]

    def _rig(self, command: str) -> str:
        result = subprocess.run(
            self._rig_argv(command), capture_output=True, timeout=RIG_COMMAND_TIMEOUT_S, check=False
        )
        if result.returncode != 0:
            raise UploadError(f"Rig command failed ({result.returncode}): {result.stderr.decode()[-300:]}")
        return result.stdout.decode()


def _drain(stream: IO[bytes], lines: list[str]) -> threading.Thread:
    def read() -> None:
        lines.extend(raw.decode(errors="replace").rstrip("\n") for raw in stream)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return thread


def _read_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _save_json(path: pathlib.Path, record: dict[str, Any]) -> None:
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(json.dumps(record, indent=1))
    staging.replace(path)
