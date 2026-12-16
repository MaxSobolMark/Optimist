"""Repack-mapping and transform helpers shared by the per-dataset factories.

These cover the pipeline pieces that are identical across datasets: RL and BC
transition repack keys, positional-camera repack entries, image-view passthrough
entries, prompt text-embedding lookup transforms and the server-built per-latent prompts of an inference config. Anything dataset-specific
(per-dataset DataConfig tails, discovery, bespoke transforms) stays in the
individual factory modules.
"""

from collections.abc import Sequence

from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
import optimist_core.text_embedding_lookup as _text_embedding_lookup
import optimist_core.transforms as _transforms


def rl_transition_repack_mapping(*, include_fps: bool) -> dict[str, str]:
    """Repack entries for one RL transition (state/action/reward/termination keys).

    `include_fps` must match whether the dataset loader emits a per-sample
    `fps` key.
    """
    mapping = {
        "state": "observation/state",
        "next_state": "next_observation/state",
        "actions": "actions",
        "action_is_pad": "action_is_pad",
        "next_actions": "next_actions",
        "prompt": "prompt",
        "reward": "reward",
        "mc_return": "mc_return",
        "termination": "termination",
        "truncation": "truncation",
    }
    if include_fps:
        mapping["fps"] = "fps"
    return mapping


def bc_transition_repack_mapping(*, include_fps: bool) -> dict[str, str]:
    """Repack entries for one sample from a loader running outside `rl_mode`.

    Outside `rl_mode` the loader emits no `next_*`, reward, `mc_return`, `termination` or
    `truncation` keys, and `RepackTransform` indexes every mapped key directly, so mapping
    them would raise. `include_fps` must match whether the loader emits a per-sample `fps`.
    """
    mapping = {
        "state": "observation/state",
        "actions": "actions",
        "action_is_pad": "action_is_pad",
        "prompt": "prompt",
    }
    if include_fps:
        mapping["fps"] = "fps"
    return mapping


def positional_camera_repack_entries(
    *, num_cameras: int = 3, include_next: bool = True
) -> dict[str, str | dict[str, str]]:
    """`image` / `next_image` repack entries for positional `cam_<i>` camera slots."""
    entries: dict = {"image": {f"cam_{i}": f"observation/cam_{i}" for i in range(num_cameras)}}
    if include_next:
        entries["next_image"] = {f"cam_{i}": f"next_observation/cam_{i}" for i in range(num_cameras)}
    return entries


def image_view_repack_entries(image_views: tuple[image_view_config.ImageViewConfig, ...]) -> dict[str, str]:
    """Passthrough repack entries for composite image views, their pad masks and their camera presence.

    The prediction view's pad mask is remapped to the generic `image_is_pad` key
    that `Transition.from_batch` reads — the loss masks out prediction frames
    clamped past the episode end (the model's `image_is_pad` field is defined
    against the prediction video's temporal axis). Other views keep their
    view-specific `<output_key>_is_pad` name. The prediction view's
    `<output_key>_camera_present` becomes the sample's `camera_present` (the slots
    whose tiles the model masks out); a model with `mask_absent_cameras` applies it
    to every view, so all views must give their absent cameras the same slots.
    """
    entries: dict[str, str] = {}
    for view_config in image_views:
        entries[view_config.output_key] = view_config.output_key
        pad_source = f"{view_config.output_key}_is_pad"
        if view_config.output_key == "prediction_video":
            entries["image_is_pad"] = pad_source
            entries["camera_present"] = f"{view_config.output_key}_camera_present"
        else:
            entries[pad_source] = pad_source
    return entries


def prompt_text_embedding_inputs(
    embeddings_dir: str | tuple[str, ...],
    manifest_file: str,
    *,
    opposite_subtasks_path: str | None = None,
    allowed_prompts: tuple[str, ...] | None = None,
    num_latent_text_slots: int | None = None,
) -> list[_transforms.DataTransformFn]:
    """Input transforms attaching precomputed text embeddings (and optional opposite-prompt embeddings).

    `allowed_prompts` restricts the accepted prompts to a subset of the store's manifest. With
    `num_latent_text_slots`, the lookup packs each sample's per-latent prompts into its text embeddings
    (see `PromptTextEmbeddingLookup`).
    """
    embedding_lookup = _text_embedding_lookup.PromptTextEmbeddingLookup(
        embeddings_dir=embeddings_dir,
        manifest_file=manifest_file,
        num_latent_text_slots=num_latent_text_slots,
    )
    inputs: list[_transforms.DataTransformFn] = []
    if allowed_prompts is not None:
        inputs.append(_text_embedding_lookup.PromptAllowlist(allowed_prompts))
    inputs.append(embedding_lookup)
    if opposite_subtasks_path is not None:
        inputs.append(
            _text_embedding_lookup.OppositePromptTextEmbeddingLookup(
                embedding_lookup=embedding_lookup,
                opposite_subtasks_path=opposite_subtasks_path,
            )
        )
    return inputs


def online_prompt_transforms(
    model_config: _model_data_spec.ModelDataSpec,
    *,
    online_text_encoder: _ltx_prompt_tokens.LtxTextEncoderConfig,
    latent_prompt_fps: float | None,
    skip_latent_prompts: Sequence[str],
    history_reads_current_step_slot: bool,
    video_leading_prompt: _text_embedding_lookup.VideoLeadingRule,
    forbid_slot_zero_latents: bool,
    forbid_prompt_overflow: bool,
    expert_prompt_skip: Sequence[str],
    one_prompt_for_every_latent: bool,
) -> list[_transforms.DataTransformFn]:
    """Per-latent prompts from a request's episode prompt and its schedule to the checked token buffer of the request.

    The serving side of the online prompt path of an inference config (see `YamMotInferenceDataConfig` for what each
    rule means). The encoding itself runs in `MotPolicy` on the buffer these leave (`encode_prompt_tokens`), outside
    the serving mesh.
    """
    num_slots = model_config.num_latent_text_slots
    if num_slots is None:
        raise ValueError("online_text_encoder needs a model that reads per-latent prompts (num_latent_text_slots).")
    if online_text_encoder.max_tokens != model_config.text_seq_len:
        raise ValueError(
            f"The online text encoder packs {online_text_encoder.max_tokens} tokens, but the model reads "
            f"{model_config.text_seq_len}."
        )
    if latent_prompt_fps is None or not latent_prompt_fps > 0:
        raise ValueError(f"online_text_encoder needs a positive latent_prompt_fps, got {latent_prompt_fps}.")
    return [
        _text_embedding_lookup.ScheduledLatentPrompts(
            latent_prompt_frame_offsets=model_config.latent_prompt_frame_offsets,
            fps=latent_prompt_fps,
            skip_prompts=tuple(skip_latent_prompts),
            leading=video_leading_prompt,
            refused_expert_prompts=tuple(expert_prompt_skip),
            one_prompt_for_every_latent=one_prompt_for_every_latent,
        ),
        _ltx_prompt_tokens.TokenizeLatentPrompts(
            _ltx_prompt_tokens.prompt_tokenizer(online_text_encoder),
            num_slots,
            forbid_overflow=forbid_prompt_overflow,
        ),
        _transforms.ValidateLatentTextInputs(
            num_slots=num_slots,
            num_latents=len(model_config.latent_covered_offsets),
            num_history_latents=model_config.num_obs_latents,
            history_prompts=model_config.latent_text_history_prompts,
            prompts_per_sample=model_config.latent_text_prompts_per_sample,
            history_reads_one_slot=history_reads_current_step_slot,
            text_key="text_token_ids",
            forbid_slot_zero_latents=forbid_slot_zero_latents,
            plan_key=(_text_embedding_lookup.LATENT_PROMPT_PLAN_KEY if forbid_slot_zero_latents else None),
        ),
        _ltx_prompt_tokens.EchoLatentPromptSlots(),
    ]
