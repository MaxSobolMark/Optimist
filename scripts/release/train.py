"""Select the initial weights for one of the five training recipes, then run the standard trainer."""

import argparse
from collections.abc import Sequence
import dataclasses
import functools
from pathlib import Path
import warnings

from etils import epath

import optimist.training.config as _config
from optimist.training.config.configs import ltx as _ltx
import optimist.training.weight_loaders as _loaders
from scripts.release import model_package as _package

_VIDEO = _ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME
_STUDENT = _ltx.LTX25_DISTILL_NAME
_BASE_ACTION = _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME
_ACTION = _ltx.LTX25_OWN_MOTION_PDD_NAME
_VALUE = _ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME


def configure(
    config: _config.TrainConfig,
    *,
    package: Path | None = None,
    video_step: str | None = None,
    fresh_experts: bool = False,
    ltx_params: str | None = None,
) -> _config.TrainConfig:
    """Choose a weight source without changing the recipe's training schedule, data or freeze rules."""
    name = config.name
    if name not in {_VIDEO, _STUDENT, _BASE_ACTION, _ACTION, _VALUE}:
        raise ValueError(f"Expected an Optimist training recipe, got {name!r}.")
    if ltx_params is not None:
        if not ltx_params or name != _VIDEO or package or video_step is not None or fresh_experts:
            raise ValueError("--ltx-params is exclusive to training optimist_base_video from a full LTX conversion.")
        return dataclasses.replace(config, weight_loader=_loaders.PretrainedVideoBackboneWeightLoader(ltx_params))

    if name in {_VIDEO, _STUDENT}:
        if fresh_experts or (name == _VIDEO and video_step is not None) or (package and video_step is not None):
            raise ValueError(
                "optimist_base_video takes Optimist-Base. optimist_distill takes Optimist-Base or a trained video step."
            )
    elif fresh_experts and package and video_step is not None:
        raise ValueError("Choose one video source for fresh experts, --package or --video-step.")
    elif not fresh_experts and not package:
        raise ValueError("Supply --package for trained experts or use --fresh-experts with --video-step.")

    distilled = name in {_ACTION, _VALUE}
    video_path = None
    if package is not None:
        package = package.expanduser().resolve()
        expected = "Optimist" if distilled else "Optimist-Base"
        actual = _package.verify_package(package).model
        if actual != expected:
            raise ValueError(f"{name} requires {expected}, got {actual}.")
        video_path = str(package / "policy/99999/params")
    if video_step is not None:
        step = epath.Path(video_step)
        if not step.name.isdecimal():
            raise ValueError("--video-step must be a numeric training step directory, such as checkpoints/video/19999.")
        video_path = str(step / "params")
    if video_path is None:
        raise ValueError("Supply a package or a video step for this recipe.")

    if name == _VIDEO:
        return dataclasses.replace(config, weight_loader=_loaders.VideoBackboneWeightLoader(video_path))
    if name == _STUDENT:
        # Resumes load the frozen teacher independently of the saved student's parameters.
        pdd = config.model.pdd
        negative = str(package / "uncond_ltx_negative.npy") if package else pdd.negative_text_embeddings_path
        pdd = dataclasses.replace(pdd, teacher_params_path=video_path, negative_text_embeddings_path=negative)
        return dataclasses.replace(
            config,
            model=dataclasses.replace(config.model, pdd=pdd),
            weight_loader=_loaders.PddStudentWeightLoader(params_path=video_path),
        )

    expert_path = None
    if package is not None and not fresh_experts:
        expert_path = str(package / ("value/19999/params" if name == _VALUE else "policy/99999/params"))
    loader = _loaders.ExpertWeightLoader(
        video_params_path=video_path, distilled=distilled, experts_params_path=expert_path
    )
    return dataclasses.replace(config, weight_loader=loader)


def parse_args(argv: Sequence[str] | None = None) -> _config.TrainConfig:
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "After the recipe, use --resume for a saved checkpoint. Before the first checkpoint only, "
            "use --recover-initial with the original weight source, seed and latent queue journal."
        ),
    )
    parser.add_argument("--package", type=Path, help="Local verified Optimist or Optimist-Base package directory")
    parser.add_argument("--video-step", help="Numeric step directory of your own teacher or distilled student")
    parser.add_argument(
        "--ltx-params", help="Converted LTX backbone params directory for initial optimist_base_video training"
    )
    parser.add_argument("--fresh-experts", action="store_true", help="Initialize new experts on the frozen video model")
    parser.add_argument("recipe", choices=(_VIDEO, _STUDENT, _BASE_ACTION, _ACTION, _VALUE))
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Standard trainer options after the recipe name")
    args = parser.parse_args(argv)
    apply_sources = functools.partial(
        configure,
        package=args.package,
        video_step=args.video_step,
        fresh_experts=args.fresh_experts,
        ltx_params=args.ltx_params,
    )
    config = _config.cli([args.recipe, *args.overrides], transform_before_validation=apply_sources)
    if config.overwrite:
        raise ValueError("--overwrite could delete initialization weights. Choose a new checkpoint directory instead.")
    if config.resume:
        warnings.warn(
            "With --resume the trainer restores a saved run. Keep the same frozen teacher and negative prompt "
            "for distillation. Verify the restored step in the trainer log.",
            UserWarning,
            stacklevel=2,
        )
    return config


if __name__ == "__main__":
    from scripts import train_value_function as _trainer

    _trainer.main(parse_args(), strict_resume=True)
