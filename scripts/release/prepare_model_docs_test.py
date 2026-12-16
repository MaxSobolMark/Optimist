import hashlib
from pathlib import Path
import sys

from huggingface_hub import ModelCard
import numpy as np
import pytest

from scripts.release import model_package as _package
from scripts.release import model_package_test as _fixtures
from scripts.release import prepare_model_docs as _docs


def _pack(root: Path, model: str = "Optimist-Base") -> Path:
    policy = _fixtures._step(root / "99999")
    value = None
    if model == "Optimist":
        _fixtures._metadata(policy, "backbone", "pdd_heads")
        value = _fixtures._step(root / "19999")
    negative = root / "negative.npy"
    np.save(negative, np.ones((3, 2)))
    np.save(negative.with_suffix(".mask.npy"), np.ones(3, dtype=bool))
    package = root / "package"
    _package.pack(model=model, policy=policy, value=value, negative=negative, output=package)
    return package


@pytest.mark.parametrize("model", ["Optimist", "Optimist-Base"])
@pytest.mark.parametrize("owner", [None, "CMU-AIRe", "example-lab"])
def test_documents_match_verified_package_and_leave_source_unchanged(tmp_path, monkeypatch, model, owner):
    package = _pack(tmp_path, model)
    before = (package / "manifest.json").read_bytes()
    output = tmp_path / "documents"
    argv = ["prepare_model_docs", "--package", str(package), "--output", str(output)]
    if owner:
        argv.extend(["--owner", owner])
    monkeypatch.setattr(sys, "argv", argv)
    _docs.main()

    assert {p.name for p in output.iterdir()} == set(_package.SUPPLEMENTAL_FILES)
    assert (output / "config.json").read_bytes() == (package / "config.json").read_bytes()
    assert (output / "LICENSE").read_bytes() == (_docs._DOCS / "LICENSE-LTX-2.x.txt").read_bytes()
    assert (output / "LTX-AUP.pdf").read_bytes() == (_docs._DOCS / "LTX-AUP.pdf").read_bytes()
    card = (output / "README.md").read_text()
    parsed = ModelCard(card)
    assert "](./figure.png)" in parsed.text
    assert (output / "figure.png").read_bytes() == (_docs._DOCS / "figure.png").read_bytes()
    repo = f"{owner or 'CMU-AIRe'}/{model}"
    source_arg = "" if repo == "CMU-AIRe/Optimist" else f" {repo}"
    assert f"bash scripts/release/serve.sh{source_arg}\n" in parsed.text
    assert f"https://huggingface.co/CMU-AIRe/{model}" in parsed.text
    assert parsed.data.license_link in parsed.text
    fields = parsed.data.extra_gated_fields
    assert len(fields) == 3
    assert set(fields.values()) == {"checkbox"}
    # The Hub validates checkbox labels as metadata keys even though the offline YAML parser accepts them.
    for label in fields:
        assert set(label).isdisjoint(".$"), label
    assert ModelCard(str(parsed)).data.extra_gated_fields == fields
    source = (_docs._DOCS / f"{model.lower()}.md").read_text()
    if owner in (None, "CMU-AIRe"):
        assert card == source
    else:
        assert [line for line in card.splitlines() if line not in source.splitlines()] == [
            f"CUDA_VISIBLE_DEVICES=0 bash scripts/release/serve.sh {repo}"
        ]
    assert (package / "manifest.json").read_bytes() == before
    files = sorted(_package.verify_package(package).files)
    notice = (output / "NOTICE").read_text()
    assert notice.startswith(model)
    assert hashlib.sha256(before).hexdigest() in notice
    assert "{{" not in notice
    assert notice.splitlines()[-len(files) :] == files


def test_reject_corrupt_package_before_creating_output(tmp_path):
    package = _pack(tmp_path)
    (package / "uncond_ltx_negative.npy").write_bytes(b"corrupt")
    output = tmp_path / "documents"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _docs.prepare(package=package, output=output)
    assert not output.exists()


def test_refuse_existing_output_or_writing_into_inputs(tmp_path, monkeypatch):
    package = _pack(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(_docs, "_DOCS", source)
    existing = tmp_path / "documents"
    existing.mkdir()
    (existing / "NOTICE").write_text("keep")
    with pytest.raises(FileExistsError):
        _docs.prepare(package=package, output=existing)
    assert (existing / "NOTICE").read_text() == "keep"
    link = tmp_path / "link"
    link.symlink_to(package)
    for root in (package, link, source):
        with pytest.raises(ValueError, match="outside"):
            _docs.prepare(package=package, output=root / "out")
        assert not (root / "out").exists()


@pytest.mark.parametrize("owner", ["", "lab/repo", "../lab", "lab\ncode", "https://example.org"])
def test_owner_must_be_one_plain_namespace(tmp_path, owner):
    with pytest.raises(ValueError, match="owner"):
        _docs.prepare(package=tmp_path, output=tmp_path / "out", owner=owner)


@pytest.mark.parametrize("template", ["{{MODEL}}", "{{MANIFEST_SHA256}}"])
def test_notice_requires_both_substitutions(tmp_path, monkeypatch, template):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model-NOTICE.txt").write_text(template)
    monkeypatch.setattr(_docs, "_DOCS", source)
    package = _pack(tmp_path)
    with pytest.raises(ValueError, match="notice"):
        _docs.prepare(package=package, output=tmp_path / "out")
    assert not (tmp_path / "out").exists()
