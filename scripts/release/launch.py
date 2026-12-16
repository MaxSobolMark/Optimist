"""Prepare and serve a trusted Optimist model package on local NVIDIA GPUs."""

import argparse
import dataclasses
import os
from pathlib import Path
import re
import sys

import huggingface_hub
from huggingface_hub.errors import GatedRepoError
from huggingface_hub.errors import HfHubHTTPError

from scripts.release import model_package as _package

_DEFAULT_SOURCE = "CMU-AIRe/Optimist"


def resolve_package(source: str | None, revision: str | None, **hub_options: str | bool | None) -> Path:
    if source is None:
        source = _DEFAULT_SOURCE
    else:
        path = Path(source).expanduser()
        if path.exists():
            if revision is not None:
                raise ValueError("--revision applies only to a Hub repository")
            return path.resolve(strict=True)
        if source.startswith((".", "/", "~")) or source.count("/") != 1:
            raise ValueError("Provide an existing package directory or a Hugging Face owner/repository")

    # The cache path includes the resolved commit. Following the symlink here would instead
    # give the content-addressed blob, which has no revision information.
    manifest = Path(huggingface_hub.hf_hub_download(source, filename="manifest.json", revision=revision, **hub_options))
    commit = manifest.parent.name
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError(f"Cannot identify the Hub commit for {manifest}")
    package = _package.read_manifest(manifest)
    print(f"Fetching {package.model} from {source} at {commit}", flush=True)
    root = huggingface_hub.snapshot_download(
        source,
        revision=commit,
        allow_patterns=["manifest.json", *package.files, *_package.SUPPLEMENTAL_FILES],
        **hub_options,
    )
    if Path(root) != manifest.parent:
        raise ValueError("The Hub snapshot does not match the resolved manifest directory")
    return Path(root)


@dataclasses.dataclass(frozen=True)
class PackageLayout:
    """Released config names and step directories with local paths for their weights and preprocessing assets."""

    policy: tuple[str, Path]
    value: tuple[str, Path] | None
    replacements: dict[str, str]


def package_layout(model: str, package: Path, assets: Path, *, best_of_n: bool) -> PackageLayout:
    from optimist.training.config.configs import ltx as _ltx

    base = model == "Optimist-Base"
    if not base and model != "Optimist":
        raise ValueError(f"Unsupported model {model!r}")
    policy = _ltx.LTX25_OWN_MOTION_NOW_NEXT_GPU_SERVE_NAME if base else _ltx.LTX25_OWN_MOTION_PDD_GPU_SERVE_NAME
    policy_dir = package / "policy/99999"
    # Replacement uses the first matching prefix. Add the shared root last.
    replacements = {_ltx.gpu_serve_step(policy, 99999): str(policy_dir)}
    value = None
    if best_of_n:
        if base:
            raise ValueError("Optimist-Base has no value scorer. Omit --best-of-n.")
        value = (_ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_GPU_SERVE_NAME, package / "value/19999")
        replacements[_ltx.gpu_serve_step(value[0], 19999)] = str(value[1])
    replacements[f"{_ltx.GPU_SERVE_ROOT}/uncond_ltx_negative.npy"] = str(package / "uncond_ltx_negative.npy")
    replacements[_ltx.GPU_SERVE_ROOT] = str(assets)
    return PackageLayout((policy, policy_dir), value, replacements)


def server_args(model: str, package: Path, assets: Path, *, best_of_n: bool, port: int) -> list[str]:
    layout = package_layout(model, package, assets, best_of_n=best_of_n)
    policy, policy_dir = layout.policy
    args = [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--interactive-candidates",
        "4" if layout.value is not None else "1",
        "--policy.config",
        policy,
        "--policy.dir",
        str(policy_dir),
    ]
    if layout.value is not None:
        value, value_dir = layout.value
        args.extend(
            ["--policy.value-config", value, "--policy.value-dir", str(value_dir), "--policy.value-devices", "1"]
        )
    paths = [f"{source}={target}" for source, target in layout.replacements.items()]
    return [*args, "--policy.path-replacements", *paths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        nargs="?",
        help=f"Hugging Face owner/repository or local package directory (default {_DEFAULT_SOURCE})",
    )
    parser.add_argument("--revision", help="Hub commit, tag or branch for the model package")
    parser.add_argument(
        "--cache-dir", type=Path, default=Path.home() / ".cache/optimist", help="Shared converted LTX assets"
    )
    parser.add_argument("--ltx-snapshot", type=Path, help="Read upstream LTX files from this local snapshot")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Prepare the model package and LTX files without starting servers."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--policy-only", action="store_true", help="Skip the local Inkling 2 Mini checker for single-plan Optimist."
    )
    mode.add_argument(
        "--best-of-n", action="store_true", help="Rank four plans with the value expert on a second GPU. Skip Inkling."
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    os.environ["JAX_PLATFORMS"] = "cpu"
    package = resolve_package(args.source, args.revision)
    print(f"Verifying {package}", flush=True)
    model = _package.verify_package(package).model
    cohost = model == "Optimist" and not (args.policy_only or args.best_of_n or args.prepare_only)
    if cohost and args.port == 8856:
        parser.error("Inkling 2 Mini uses port 8856. Choose another --port for Optimist or pass --policy-only.")

    from scripts.release import ltx_assets as _assets

    print(f"Preparing shared LTX files for {model}", flush=True)
    assets = _assets.prepare_ltx(args.cache_dir.expanduser(), args.ltx_snapshot)
    print(f"Verified {model} package and LTX assets at {assets}", flush=True)
    if args.prepare_only:
        return
    flags = server_args(model, package, assets, best_of_n=args.best_of_n, port=args.port)
    # Start a clean GPU process so the conversion's CPU backend and tensors cannot survive.
    command = [sys.executable, "-m", "scripts.serve_policy", *flags]
    if cohost:
        from scripts.release import inkling as _inkling

        _inkling.serve(command, cache_dir=args.cache_dir.expanduser(), port=args.port)
        return
    os.execve(sys.executable, command, {**os.environ, "JAX_PLATFORMS": "cuda"})


def cli() -> None:
    try:
        main()
    except HfHubHTTPError as error:
        if isinstance(error, GatedRepoError) or (error.response is not None and error.response.status_code == 401):
            if not huggingface_hub.get_token():
                error.add_note("Sign in on this machine with 'uvx --from huggingface_hub hf auth login' and retry.")
            else:
                error.add_note("Check that your Hugging Face token can read the requested repository.")
            error.add_note("Accept the access terms for the requested model and Lightricks/LTX-2.5-Diffusers.")
        raise


if __name__ == "__main__":
    cli()
