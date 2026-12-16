"""Check storage references and compare packaged notices with the checkout containing this script."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import re
import tarfile
import zipfile

_BUCKET = re.compile(rb"(?:gs://|/gcs/)([A-Za-z0-9][A-Za-z0-9._-]*)")
_PLACEHOLDER = re.compile(rb"YOUR-[A-Z0-9-]+")
_PRIVATE_PATH = re.compile(rb"/(?:Users|home|nfs|mnt|data/(?:user_data|group_data))/([\w.-]+)")
_EXAMPLE_DIRS = {
    b"/home/ada",
    b"/home/bob",
    b"/home/carol",
    b"/nfs/shared",
    b"/nfs/project",
    b"/mnt/YOUR-SERVING-ROOT",
    b"/mnt/reencode_tmpfs",
}
_REQUIRED = ("optimist/training/config/configs/ltx.py", "optimist_core/argus_step_vocabulary.json.gz")
_ROOT = Path(__file__).resolve().parents[2]
_WHEEL_NOTICES = {
    "optimist/LICENSE": "LICENSE",
    "optimist/LICENSE_GEMMA.txt": "LICENSE_GEMMA.txt",
    "optimist/notices.md": "docs/release/notices.md",
    "optimist/weight_terms/LICENSE-LTX-2.x.txt": "docs/release/LICENSE-LTX-2.x.txt",
    "optimist/weight_terms/LTX-AUP.pdf": "docs/release/LTX-AUP.pdf",
    "optimist_core/yam.urdf": "packages/optimist-core/src/optimist_core/yam.urdf",
    "optimist_client/msgpack_numpy.py": "packages/optimist-client/src/optimist_client/msgpack_numpy.py",
    "third_party/maxdiffusion/LICENSE": "third_party/maxdiffusion/LICENSE",
}
_SOURCE_NOTICES = {name: name for name in (*_WHEEL_NOTICES.values(), "third_party/qwix/LICENSE")}


def _check_member(name: str, body: bytes, notices: dict[str, str]) -> None:
    if name in notices and body != (_ROOT / notices[name]).read_bytes():
        raise ValueError(f"Notice-bearing file differs from the source checkout: {name}")
    if name.endswith(".gz"):
        body = gzip.decompress(body)
    if name.endswith("_test.py") or name.startswith(("third_party/", "maxdiffusion/")):
        return
    for match in _BUCKET.finditer(body):
        bucket = match[1]
        if bucket == b"bucket" or _PLACEHOLDER.fullmatch(bucket):
            continue
        if name == "data_pipeline/droid_single/README.md" and bucket == b"gresearch":
            continue
        raise ValueError(f"Review storage reference in {name}")
    if any(match[0] not in _EXAMPLE_DIRS for match in _PRIVATE_PATH.finditer(body)):
        raise ValueError(f"Review absolute path in {name}")


def verify_distribution(path: Path) -> None:
    """Inspect first-party files without importing the package or extracting the archive."""
    names: set[str] = set()
    if path.suffix == ".whl":
        notices = _WHEEL_NOTICES
        with zipfile.ZipFile(path) as wheel:
            for entry in wheel.infolist():
                name = entry.filename
                if name.endswith(".dist-info/direct_url.json"):
                    raise ValueError("Installer metadata in wheel")
                if "_test_fixtures" in Path(name).parts:
                    raise ValueError(f"Test fixture in inference wheel: {name}")
                _check_member(name, wheel.read(entry), notices)
                names.add(name)
    else:
        notices = _SOURCE_NOTICES
        with tarfile.open(path, "r:gz") as source:
            for member in source:
                if not member.isfile():
                    continue
                name = member.name.removeprefix("optimist/")
                stream = source.extractfile(member)
                if stream is None:
                    raise ValueError(f"Cannot read {name}")
                with stream:
                    _check_member(name, stream.read(), notices)
                names.add(name)
    if missing := notices.keys() - names:
        raise ValueError(f"Missing notice-bearing files: {', '.join(sorted(missing))}")
    for suffix in _REQUIRED:
        if not any(name == suffix or name.endswith("/" + suffix) for name in names):
            raise ValueError(f"Missing {suffix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    for artifact in parser.parse_args().artifacts:
        verify_distribution(artifact)
        print(f"Storage and notice checks passed for {artifact.name}")
