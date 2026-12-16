"""Exercise storage and notice checks on archive members, including compressed provenance."""

import gzip
import io
from pathlib import Path
import tarfile
import zipfile

import pytest

from scripts.release import verify_distribution as _distribution


def _files(suffix: str) -> dict[str, bytes]:
    root = Path(__file__).resolve().parents[2]
    mapping = _distribution._WHEEL_NOTICES if suffix == ".whl" else _distribution._SOURCE_NOTICES
    return {name: (root / source).read_bytes() for name, source in mapping.items()}


def _write(path: Path, files: dict[str, bytes]) -> None:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path, "w") as wheel:
            for name, data in files.items():
                wheel.writestr(name, data)
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name, data in files.items():
                entry = tarfile.TarInfo("optimist/" + name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))


@pytest.mark.parametrize("suffix", [".whl", ".tar.gz"])
@pytest.mark.parametrize(
    ("source", "vocabulary", "failure"),
    [
        ("gs://YOUR-EU-DATA", "gs://YOUR-US-TEXT", None),
        ("gs://example-private/path", "gs://YOUR-US-TEXT", "ltx.py"),
        ("/home/operator/run", "gs://YOUR-US-TEXT", "absolute path"),
        ("gs://YOUR-EU-DATA", "/gcs/example-private/path", "vocabulary"),
    ],
)
def test_storage_references(
    tmp_path: Path, monkeypatch, suffix: str, source: str, vocabulary: str, failure: str | None
):
    path = tmp_path / ("release" + suffix)
    files = {
        **_files(suffix),
        "optimist/training/config/configs/ltx.py": source.encode(),
        "optimist_core/argus_step_vocabulary.json.gz": gzip.compress(vocabulary.encode()),
    }
    _write(path, files)
    monkeypatch.chdir(tmp_path)
    if failure is None:
        _distribution.verify_distribution(path)
    else:
        with pytest.raises(ValueError, match=failure):
            _distribution.verify_distribution(path)


@pytest.mark.parametrize(
    ("suffix", "name"),
    [
        (".whl", "optimist/notices.md"),
        (".whl", "optimist/weight_terms/LICENSE-LTX-2.x.txt"),
        (".whl", "optimist/weight_terms/LTX-AUP.pdf"),
        (".whl", "third_party/maxdiffusion/LICENSE"),
        (".tar.gz", "third_party/qwix/LICENSE"),
        (".tar.gz", "docs/release/notices.md"),
    ],
)
def test_missing_and_changed_notices(tmp_path, suffix, name):
    path = tmp_path / ("release" + suffix)
    files = _files(suffix)
    original = files.pop(name)
    _write(path, files)
    with pytest.raises(ValueError, match="Missing notice-bearing files") as missing:
        _distribution.verify_distribution(path)
    assert name in str(missing.value)

    files[name] = original[:32]
    _write(path, files)
    with pytest.raises(ValueError, match="differs from the source checkout") as changed:
        _distribution.verify_distribution(path)
    assert name in str(changed.value)


def test_scheduler_fixture_stays_out_of_inference_wheel(tmp_path):
    path = tmp_path / "release.whl"
    _write(path, {"optimist/video_prediction/_test_fixtures/fastwam_scheduler_continuous.py": b"import torch"})
    with pytest.raises(ValueError, match="Test fixture in inference wheel"):
        _distribution.verify_distribution(path)
