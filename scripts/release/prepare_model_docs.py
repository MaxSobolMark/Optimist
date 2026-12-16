"""Write the model card, LeRobot config, figure and license documents for a verified local package."""

import argparse
import hashlib
from pathlib import Path
import re

from scripts.release import model_package as _package

_DOCS = Path(__file__).resolve().parents[2] / "docs" / "release"


def prepare(*, package: Path, output: Path, owner: str | None = None) -> None:
    if owner is not None and not re.fullmatch(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", owner):
        raise ValueError("Expected a plain Hub owner name, e.g. example-lab")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    package = package.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(package) or output.is_relative_to(_DOCS.resolve()):
        raise ValueError("Choose an output directory outside the package and source documents")

    notice = (_DOCS / "model-NOTICE.txt").read_text(encoding="utf-8")
    if "{{MODEL}}" not in notice or "{{MANIFEST_SHA256}}" not in notice:
        raise ValueError("The notice must include both {{MODEL}} and {{MANIFEST_SHA256}}")

    manifest = _package.verify_package(package)
    digest = hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest()
    notice = notice.replace("{{MODEL}}", manifest.model).replace("{{MANIFEST_SHA256}}", digest)
    notice = notice.rstrip("\n") + "\n" + "\n".join(sorted(manifest.files)) + "\n"
    card = (_DOCS / f"{manifest.model.lower()}.md").read_bytes()
    if owner is not None and owner != "CMU-AIRe":
        command = b"bash scripts/release/serve.sh"
        original = command if manifest.model == "Optimist" else command + b" CMU-AIRe/Optimist-Base"
        if card.count(original + b"\n") != 1:
            raise ValueError("Cannot identify the launch command in the model card")
        card = card.replace(original + b"\n", command + f" {owner}/{manifest.model}\n".encode())
    documents = {
        "config.json": _package.LEROBOT_CONFIG_BYTES,
        "README.md": card,
        "figure.png": (_DOCS / "figure.png").read_bytes(),
        "LICENSE": (_DOCS / "LICENSE-LTX-2.x.txt").read_bytes(),
        "LTX-AUP.pdf": (_DOCS / "LTX-AUP.pdf").read_bytes(),
        "NOTICE": notice.encode(),
    }
    if not all(documents.values()):
        raise ValueError("Empty model document")
    output.mkdir(parents=True)
    for name, body in documents.items():
        with (output / name).open("xb") as stream:
            stream.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Local directory containing manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the model documents")
    parser.add_argument("--owner", help="Hub namespace for the quick start (default CMU-AIRe)")
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
