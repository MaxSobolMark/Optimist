import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time

import pytest

from apps.planner_harness import config as _config
from apps.planner_harness.console import uploads

RUN = "20261209T170601Z-test"

# A stand-in for gcloud's storage commands over a local directory ($FAKE_GCS_ROOT/<bucket>/<object>); with
# $FAKE_GCS_FAIL set, every command fails as gcloud does when it cannot reach GCS.
FAKE_GCLOUD = r"""
import base64, hashlib, os, pathlib, re, shutil, sys
root = pathlib.Path(os.environ["FAKE_GCS_ROOT"])
args = sys.argv[1:]
if os.environ.get("FAKE_GCS_FAIL"):
    sys.exit("ERROR: (gcloud.storage) could not reach storage.googleapis.com")
def local(url):
    return root / url.removeprefix("gs://")
if args[:2] == ["storage", "rsync"]:
    exclude = re.compile(args[args.index("--exclude") + 1])
    source, destination = pathlib.Path(args[-2]), local(args[-1])
    for path in source.rglob("*"):
        relative = path.relative_to(source).as_posix()
        if path.is_file() and not exclude.search(relative):
            (destination / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination / relative)
elif args[:2] == ["storage", "ls"]:
    prefix = local(args[2].removesuffix("/**"))
    found = sorted(path for path in prefix.rglob("*") if path.is_file()) if prefix.is_dir() else []
    if not found:
        sys.exit("ERROR: (gcloud.storage.ls) One or more URLs matched no objects.")
    for path in found:
        print("gs://" + path.relative_to(root).as_posix())
elif args[:3] == ["storage", "cp", "-"]:
    target = local(args[3])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(sys.stdin.buffer.read())
elif args[:3] == ["storage", "objects", "describe"]:
    target = local(args[3])
    if not target.is_file():
        sys.exit("ERROR: (gcloud.storage.objects.describe) The following URLs matched no objects")
    print(base64.b64encode(hashlib.md5(target.read_bytes()).digest()).decode())
else:
    sys.exit(f"fake gcloud: unknown command {args}")
"""

SPEC = _config.Uploads(planner="gs://bucket/planner_harness/runs", rollouts="gs://bucket/rollouts/ladder")


@pytest.fixture
def gcs(tmp_path: pathlib.Path, monkeypatch) -> pathlib.Path:
    root = tmp_path / "gcs"
    root.mkdir()
    monkeypatch.setenv("FAKE_GCS_ROOT", str(root))
    return root


@pytest.fixture
def uploader(tmp_path: pathlib.Path, gcs: pathlib.Path) -> uploads.Uploader:
    gcloud = tmp_path / "bin" / "gcloud"
    gcloud.parent.mkdir()
    gcloud.write_text(f"#!{sys.executable}\n{FAKE_GCLOUD}")
    gcloud.chmod(0o755)
    return uploads.Uploader(SPEC, tmp_path / "runs", "local", gcloud=str(gcloud), render_wait_s=1.0, render_poll_s=0.1)


def _trial(tmp_path: pathlib.Path, name: str = RUN, *, ended: bool = True, host: str = "local") -> pathlib.Path:
    """A launcher run directory and its rig rollout directory, as a finished trial leaves them."""
    rollout = tmp_path / "rollouts" / name
    episode = rollout / "episodes" / "episode_001"
    episode.mkdir(parents=True)
    (episode / "outcome.json").write_text(json.dumps({"outcome": "success"}))
    (episode / "review.mp4").write_bytes(os.urandom(300_000))
    (rollout / f"rollout_{name}.json").write_text("{}")
    run_dir = tmp_path / "runs" / name
    (run_dir / "request-0001").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"rig_host": host, "rig_rollout": str(rollout)}))
    (run_dir / "events.jsonl").write_text('{"event": "observation"}\n')
    (run_dir / "request-0001" / "decision.json").write_text("{}")
    (run_dir / uploads.TRANSCRIPT_FILE).write_text("2026-12-09T17:06:01.000Z $ launcher live\n")
    if ended:
        (run_dir / "exit.json").write_text(json.dumps({"returncode": 0}))
    return run_dir


def _files(directory: pathlib.Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes() for path in directory.rglob("*") if path.is_file()
    }


def test_a_finished_trial_uploads_both_halves_and_keeps_its_local_copies(uploader, gcs, tmp_path):
    run_dir = _trial(tmp_path)
    rollout = tmp_path / "rollouts" / RUN
    before = _files(rollout)

    record = uploader.upload(RUN)

    assert record["state"] == uploads.UPLOADED
    assert uploads.read_status(run_dir) == record
    planner_copy = _files(gcs / "bucket" / "planner_harness" / "runs" / RUN)
    assert planner_copy == {name: data for name, data in _files(run_dir).items() if name != uploads.UPLOAD_FILE}
    assert record["planner"]["files"] == len(planner_copy)
    tar_bytes = (gcs / "bucket" / "rollouts" / "ladder" / f"{RUN}.tar").read_bytes()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as archive:
        unpacked = {
            member.name.removeprefix(f"{RUN}/"): archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    assert unpacked == before
    assert record["rollout"] == {
        "state": uploads.UPLOADED,
        "url": f"{SPEC.rollouts}/{RUN}.tar",
        "md5": hashlib.md5(tar_bytes).hexdigest(),
        "bytes": len(tar_bytes),
        "files": len(before),
    }
    # Nothing is deleted on either computer.
    assert _files(rollout) == before
    assert (run_dir / "events.jsonl").is_file()


def test_a_failed_upload_is_recorded_and_retried_until_it_succeeds(uploader, gcs, tmp_path, monkeypatch):
    _trial(tmp_path)
    monkeypatch.setenv("FAKE_GCS_FAIL", "1")
    record = uploader.upload(RUN)
    assert record["state"] == uploads.FAILED
    assert "could not reach storage.googleapis.com" in record["error"]
    assert uploader.pending() == [RUN]

    monkeypatch.delenv("FAKE_GCS_FAIL")
    assert uploader.upload(RUN)["state"] == uploads.UPLOADED
    assert uploader.pending() == []


def test_pending_leaves_out_running_trials_other_rigs_and_uploaded_trials(uploader, tmp_path):
    _trial(tmp_path, "20261209T010000Z-done")
    _trial(tmp_path, "20261209T020000Z-running", ended=False)
    _trial(tmp_path, "20261209T030000Z-yam", host="yam-pc")
    _trial(tmp_path, "20261209T040000Z-later")
    assert uploader.pending() == ["20261209T010000Z-done", "20261209T040000Z-later"]
    uploader.upload("20261209T010000Z-done")
    assert uploader.pending() == ["20261209T040000Z-later"]
    with pytest.raises(uploads.UploadError, match="has not ended"):
        uploader.upload("20261209T020000Z-running")


def test_a_rollout_archived_earlier_and_gone_from_the_rig_counts_as_in_gcs(uploader, gcs, tmp_path):
    run_dir = _trial(tmp_path)
    archived = gcs / "bucket" / "rollouts" / "ladder" / f"{RUN}.tar"
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"an earlier archive")
    for path in sorted((tmp_path / "rollouts" / RUN).rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    (tmp_path / "rollouts" / RUN).rmdir()

    record = uploader.upload(RUN)

    assert record["state"] == uploads.UPLOADED
    assert record["rollout"]["state"] == "already in GCS"
    assert record["rollout"]["md5"] == hashlib.md5(b"an earlier archive").hexdigest()
    assert archived.read_bytes() == b"an earlier archive"
    assert (gcs / "bucket" / "planner_harness" / "runs" / RUN / "events.jsonl").is_file()
    assert uploads.read_status(run_dir)["state"] == uploads.UPLOADED


def test_the_rollout_waits_for_its_review_renders(uploader, tmp_path):
    _trial(tmp_path)
    rollout = tmp_path / "rollouts" / RUN
    # A process whose command line reads like the client's review render of this rollout.
    render = subprocess.Popen(
        ["bash", "-c", f"exec -a 'python -m apps.planner_harness.rig_client.recording {rollout} x 1' sleep 30"]
    )
    try:
        time.sleep(0.2)
        record = uploader.upload(RUN)
    finally:
        render.kill()
        render.wait()
    assert record["state"] == uploads.FAILED
    assert "still rendering" in record["error"]
    assert uploader.upload(RUN)["state"] == uploads.UPLOADED


def test_the_aspire_recorders_detached_renders_hold_the_upload_too(tmp_path):
    import re

    from apps.planner_harness.rig_client import recording

    rollout = tmp_path / "rollouts" / RUN
    command = " ".join(recording.aspire_reviews_argv(rollout / f"rollout_{RUN}"))
    assert re.search(uploads.render_pattern(str(rollout)), command)


def test_labels_rewritten_after_the_upload_go_next_to_the_tar(uploader, gcs, tmp_path):
    run_dir = _trial(tmp_path)
    uploader.upload(RUN)
    grade = json.dumps({"outcome": "failure"}).encode()

    uploader.upload_labels(RUN, {"episodes/episode_001/grade.json": grade})

    labels = gcs / "bucket" / "rollouts" / "ladder" / f"{RUN}.labels"
    assert (labels / "episodes" / "episode_001" / "grade.json").read_bytes() == grade
    record = uploads.read_status(run_dir)
    assert record["state"] == uploads.UPLOADED
    assert list(record["labels"]) == ["episodes/episode_001/grade.json"]
    with pytest.raises(uploads.UploadError, match="not a path inside"):
        uploader.upload_labels(RUN, {"../elsewhere.json": b"{}"})


def test_gcloud_runs_after_sourcing_the_configured_environment(tmp_path, gcs):
    env_file = tmp_path / "env.sh"
    env_file.write_text(f"export FAKE_GCS_ROOT={gcs / 'sourced'}\n")
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(f"#!{sys.executable}\n{FAKE_GCLOUD}")
    gcloud.chmod(0o755)
    spec = _config.Uploads(planner=SPEC.planner, rollouts=SPEC.rollouts, gcloud_env=str(env_file))
    uploader = uploads.Uploader(spec, tmp_path / "runs", "local", gcloud=str(gcloud))
    _trial(tmp_path)
    assert uploader.upload(RUN)["state"] == uploads.UPLOADED
    assert (gcs / "sourced" / "bucket" / "rollouts" / "ladder" / f"{RUN}.tar").is_file()


@pytest.mark.parametrize("url", ["s3://bucket/x", "gs://bucket/x/", "gs://"])
def test_upload_prefixes_must_be_gcs_prefixes(url):
    with pytest.raises(ValueError, match="gs:// prefix"):
        _config.Uploads(planner=url, rollouts="gs://bucket/y")


def test_the_object_md5_reads_gcs_base64(uploader, gcs):
    target = gcs / "bucket" / "object"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"data")
    assert uploader._object_md5("gs://bucket/object") == hashlib.md5(b"data").hexdigest()
    assert uploader._object_md5("gs://bucket/missing") is None
