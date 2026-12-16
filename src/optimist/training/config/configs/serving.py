"""Serving configuration paths and policy metadata.

A serving config publishes `policy_metadata` that clients read on connect: the camera crop geometry the model trained
with, the video sampler it runs, and the prompt style and schedule protocol it builds its latent prompts under.
"""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any

from optimist_core import text_embedding_lookup as _text_embedding_lookup
import optimist_core.image_view_config as _image_view_config


def parse_path_replacements(entries: Sequence[str], *, option: str = "--policy.path-replacements") -> dict[str, str]:
    """Path replacement entries ("OLD=NEW") as an OLD -> NEW prefix mapping."""
    replacements = {}
    for entry in entries:
        old_prefix, separator, new_prefix = entry.partition("=")
        if not separator or not old_prefix or not new_prefix:
            raise ValueError(f"{option} entries are OLD=NEW, got {entry!r}.")
        if old_prefix in replacements:
            raise ValueError(f"{option} names {old_prefix!r} twice.")
        replacements[old_prefix] = new_prefix
    return replacements


def replace_path_prefixes(value: object, replacements: Mapping[str, str]) -> object:
    """`value` (a config, or any of its fields) with every string that starts with an OLD prefix of `replacements`
    starting with its NEW prefix instead. When several OLD prefixes match, the first in `replacements`' order wins."""
    match value:
        case str():
            for old_prefix, new_prefix in replacements.items():
                if value.startswith(old_prefix):
                    return new_prefix + value.removeprefix(old_prefix)
            return value
        case tuple() | list():
            return type(value)(replace_path_prefixes(item, replacements) for item in value)
        case Mapping():
            return {key: replace_path_prefixes(item, replacements) for key, item in value.items()}
        case _ if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.replace(
                value,
                **{
                    field.name: replace_path_prefixes(getattr(value, field.name), replacements)
                    for field in dataclasses.fields(value)
                    if field.init
                },
            )
        case _:
            return value


def serve_policy_metadata(trainer: Any, **metadata: Any) -> dict[str, Any]:
    """The `policy_metadata` of a serving twin of `trainer`: `trainer`'s own and `metadata`, plus the
    `camera_crop_geometry` of the camera crop `trainer` trained with (`image_view_config.camera_crop_policy_metadata`).

    A client that crops its own camera frames reads the geometry to reproduce the training windows. A trainer without a
    camera crop publishes none, so a client asked to crop against it has nothing to crop by. Empty when there is
    nothing to publish.
    """
    return {
        **(trainer.policy_metadata or {}),
        **metadata,
        **_image_view_config.camera_crop_policy_metadata(getattr(trainer.data, "camera_crop", None)),
    }


def video_sampler_metadata(model: Any) -> dict[str, Any]:
    """The `video_sampler` entry of the `policy_metadata` of a serve twin: the solver and pass count `model` samples
    its generated futures with, read from the model's own backbone so the published sampler is the one that runs."""
    return {"solver": model.backbone.validation_solver, "passes": model.backbone.validation_num_steps}


def with_pdd_video_passes(train_config: Any, num_passes: int) -> Any:
    """`train_config`, a serve twin that samples video with the PDD solver, sampling in `num_passes` passes instead.

    The backbone's `validation_num_steps` and the published `video_sampler` change together, so the metadata a client
    reads stays what the server runs. A config that does not sample with the PDD solver or publishes no `video_sampler`
    is refused, as is a pass count its heads were not trained for (`PddConfig.block_nodes`), before any weight is
    loaded.
    """
    model = train_config.model
    metadata = train_config.policy_metadata or {}
    solver = getattr(getattr(model, "backbone", None), "validation_solver", None)
    if solver != "pdd" or "video_sampler" not in metadata:
        raise ValueError(
            f"Config {train_config.name!r} does not sample video with the PDD solver and publish its video_sampler, "
            f"so it has no pass count to choose (solver {solver!r}, video_sampler {metadata.get('video_sampler')!r})."
        )
    if model.pdd is None:
        raise ValueError(f"Config {train_config.name!r} samples with the PDD solver but has no pdd settings.")
    model.pdd.block_nodes(num_passes)
    sampled_model = dataclasses.replace(
        model, backbone=dataclasses.replace(model.backbone, validation_num_steps=num_passes)
    )
    return dataclasses.replace(
        train_config,
        model=sampled_model,
        policy_metadata={**metadata, "video_sampler": video_sampler_metadata(sampled_model)},
    )


# The prompt styles a server publishes (`latent_prompt_style_metadata`), which a client plans against. In the
# sentence style, slot 0 holds one episode sentence, which the experts read, and each latent reads an arm-prefixed Argus
# step. In the ABC subtask style the video model reads Argus v1 steps (a step names its arms only in a native "left arm:
# ...; right arm: ..." compound) led by the step at the current frame, while the experts read the sentence of the ABC
# subtask under way (slot 0).
SENTENCE_ARM_PREFIXED_PROMPT_STYLE: Mapping[str, str] = {
    "episode_prompt": "sentence",
    "latent_prompts": "argus_arm_prefixed_steps",
    "experts_read": "episode_prompt",
}
ABC_SUBTASK_V1_PROMPT_STYLE: Mapping[str, str] = {
    "episode_prompt": "abc_subtask_sentence",
    "latent_prompts": "argus_v1_steps",
    "experts_read": "subtask_sentence",
    "video_leading": "start_frame_step",
}
# In the now/next style, the video model and the experts read one "Now: <step>. Next: <next step>." string, built from
# Flora v2 steps (Argus clockfix where Flora has none) at the current frame, in slot 0 and in every latent.
NOW_NEXT_FLORA_V2_PROMPT_STYLE: Mapping[str, str] = {
    "episode_prompt": "now_next",
    "latent_prompts": "now_next",
    "experts_read": "now_next",
    "step_vocabulary": "flora_v2",
}


def latent_prompt_style_metadata(
    model: Any,
    *,
    latent_prompt_fps: float,
    skip_latent_prompts: Sequence[str],
    prompt_style: Mapping[str, str] = SENTENCE_ARM_PREFIXED_PROMPT_STYLE,
    one_prompt_for_every_latent: bool = False,
) -> dict[str, Any]:
    """The `policy_metadata` of a server that builds each latent's prompt from a request's prompt schedule.

    A client plans its prompts against this, so it states exactly the rule the server applies (see
    `text_embedding_lookup.latent_prompts_from_schedule`): the frame offsets (seconds) each latent of `model` reads,
    the frame rate they round up to whole frames at, the prompts that count as none, and the time past the current frame
    that the schedule's last window must end no earlier than, for no latent to read an uncovered frame (windows are
    end-exclusive, so that is one frame after the last frame any latent reads). It also names the `prompt_style` the
    model trained on.

    A server with `one_prompt_for_every_latent` reads the request's prompt in every latent whatever the schedule, and
    refuses a schedule whose windows hold other text: its protocol says so (`window_prompts`), and a client sends the
    one prompt without a schedule.
    """
    frame_offsets = model.latent_prompt_frame_offsets
    protocol: dict[str, Any] = {
        "key": "prompt_schedule",
        "window_fields": ["start_s", "end_s", "prompt"],
        "clock": "seconds from the current frame, windows sorted and not overlapping, each end-exclusive",
        "min_last_window_end_s": _text_embedding_lookup.schedule_end_covering_all_frames_s(
            frame_offsets, latent_prompt_fps
        ),
    }
    if one_prompt_for_every_latent:
        protocol["window_prompts"] = "request_prompt_only"
    return {
        "latent_prompt_frame_offsets": [list(offsets) for offsets in frame_offsets],
        "latent_prompt_fps": latent_prompt_fps,
        "skip_latent_prompts": list(skip_latent_prompts),
        "prompt_style": dict(prompt_style),
        "prompt_schedule_protocol": protocol,
    }
