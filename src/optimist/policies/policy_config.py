from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import logging
import pathlib
from typing import Any

from etils import epath
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

import optimist.models.model as _model
import optimist.policies.mot_policy as _mot_policy
import optimist.policies.policy as _policy
from optimist.training import checkpoint_markers as _checkpoint_markers
from optimist.training import checkpoints as _checkpoints
from optimist.training import config as _config
from optimist.training import init_state as _init_state
from optimist.training import sharding as _sharding
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.ltx_text_encoder as _ltx_text_encoder
from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import unified_state_action_spaces as _unified_state_action_spaces
import optimist_core.array_typing as at
import optimist_core.download as download
import optimist_core.normalize as _normalize
import optimist_core.text_embedding_lookup as _text_embedding_lookup
import optimist_core.transforms as transforms
from optimist_data.data_config import remap_chunk_delta_norm_stats
from optimist_data.data_config import validate_quantile_scheme


def resolve_checkpoint_dir(checkpoint_dir: pathlib.Path | str) -> epath.Path | pathlib.Path:
    """A step directory the restores can read: a `gs://` one in place, anything else through the local cache.

    The JAX restores read only the weights (`params`), the norm stats and the metadata, never the training state
    that sits beside them, so copying a `gs://` step directory to the cache would move the whole thing (tens of
    GB of optimizer state included) for nothing.
    """
    if str(checkpoint_dir).startswith("gs://"):
        return epath.Path(str(checkpoint_dir))
    return download.maybe_download(str(checkpoint_dir))


def require_robot_model_gripper_poses(
    train_config: _config.TrainConfig, data_config: _config.DataConfig, checkpoint_dir: epath.Path | pathlib.Path
) -> None:
    """Refuse to serve a checkpoint whose unified-space gripper poses follow another convention than this code's.

    Unified state/action spaces take their gripper poses from the robot models; checkpoints trained before that
    used a fitted calibration, so serving them here would feed the model poses shifted from what it learned,
    with nothing raising. Checkpoints record the convention they were saved under
    (`checkpoint_markers.save_pose_convention`) and one that lacks the record or holds another value is refused. Data
    configs without a unified mapping are unaffected.
    """
    if data_config.unified_state_mapping is None and data_config.unified_action_space_mapping is None:
        return
    convention = _checkpoint_markers.load_pose_convention(checkpoint_dir / "assets")
    if convention is not None and _unified_state_action_spaces.has_robot_model_gripper_poses(convention):
        return
    raise ValueError(
        f"Checkpoint {checkpoint_dir} (config {train_config.name!r}) was not saved under the robot-model gripper "
        f"pose convention: its assets/{_checkpoint_markers.POSE_CONVENTION_FILENAME} is "
        f"{'missing' if convention is None else repr(convention)}. Unified-space poses changed from the fitted "
        "calibration to the robot models, so serving it here would silently mis-place the grippers. Serve it with "
        "code from before the robot-model gripper-pose change, or retrain under the current convention."
    )


def require_current_token_positions(
    train_config: _config.TrainConfig, model_config: Any, checkpoint_dir: epath.Path | pathlib.Path
) -> None:
    """Refuse to serve a checkpoint whose experts and other non-video tokens were trained under another token position
    convention than this code places them under.

    Those tokens load into the same shapes under any convention and would silently read other positions. The model
    config says which convention its weights follow (`token_position_convention`), and checkpoints record the one they
    were saved under (`checkpoint_markers.save_token_position_convention`); a checkpoint that records none is refused,
    since nothing says which convention it was trained under (`checkpoint_markers.attest_token_position_convention`
    records it). A model without such tokens is unaffected, as is anything that is not a joint video model. Resuming a
    run applies the same check (`checkpoints.require_resumable_token_positions`).
    """
    _checkpoints.require_current_token_positions_recorded_at(
        checkpoint_dir, model_config, source=f"Checkpoint {checkpoint_dir} (config {train_config.name!r})"
    )


def assert_future_generator_geometry_matches(
    action_config: _joint_config.JointVideoModelConfig,
    generator_config: _joint_config.JointVideoModelConfig,
) -> None:
    """The action expert consumes the generator's latents directly, so both must agree on latent geometry."""
    geometry_fields = (
        "latent_channels",
        "obs_num_frames",
        "pred_num_frames",
        "pixel_height",
        "pixel_width",
        "num_cameras",
        "prediction_video_offsets",
        "text_dim",
        "text_seq_len",
        "vae_temporal_downsample_factor",
    )
    differences = [
        f"{field}: action={getattr(action_config, field)!r}, generator={getattr(generator_config, field)!r}"
        for field in geometry_fields
        if getattr(action_config, field) != getattr(generator_config, field)
    ]
    if differences:
        raise ValueError("IDM action and future-generator latent geometry differ: " + "; ".join(differences))


def restore_joint_video_model(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    mesh: jax.sharding.Mesh,
    include_decoder: bool,
) -> nnx.Module:
    """Restore a full-depth joint video model as a live model, with its VAE decoder when requested.

    Decoder-enabled models use the validation restore path.
    The frozen VAE comes from its configured asset because online-encoding checkpoints
    can contain only the encoder. Without decoding, floating-point parameters are restored
    in the model's compute dtype through the actor-critic restore path.
    """
    model_config = train_config.model
    if model_config.backbone_feature_depth is not None:
        raise ValueError("Video generation needs a full-depth backbone; this config truncates it.")
    require_current_token_positions(train_config, model_config, resolve_checkpoint_dir(checkpoint_dir))

    restore_model_config = dataclasses.replace(
        model_config, backbone=dataclasses.replace(model_config.backbone, vae_include_decoder=include_decoder)
    )
    restore_config = dataclasses.replace(train_config, model=restore_model_config)
    local_checkpoint_dir = resolve_checkpoint_dir(checkpoint_dir)
    if not local_checkpoint_dir.name.isdigit():
        raise ValueError(
            f"Restoration requires a step directory named with its integer checkpoint step; got {local_checkpoint_dir}."
        )
    if include_decoder:
        init_result = _init_state.init_train_state(restore_config, jax.random.key(1), mesh, resume=True)
        restore_spec = _checkpoints.build_validation_restore_spec(restore_config, init_result)
        checkpoint_manager = _checkpoints.open_checkpoint_manager(str(local_checkpoint_dir.parent))
        try:
            restored_params = _checkpoints.restore_validation_state(
                checkpoint_manager,
                int(local_checkpoint_dir.name),
                restore_spec,
            )
        finally:
            checkpoint_manager.close()
        model = nnx.merge(restore_spec.critic_model_def, restored_params)
    else:
        params_dtype = jnp.bfloat16 if restore_model_config.dtype == "bfloat16" else jnp.float32
        model = _checkpoints.restore_model(
            restore_config,
            str(local_checkpoint_dir.parent),
            int(local_checkpoint_dir.name),
            mesh,
            jax.random.key(1),
            params_dtype=params_dtype,
        )
    return model


def _load_future_generator(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    mesh: jax.sharding.Mesh,
    video_sample_kwargs: dict[str, Any] | None,
    include_decoder: bool,
) -> tuple[_mot_policy.GenerateFutureLatentsFn, _mot_policy.DecodeFutureLatentsFn | None]:
    """Restore a full-depth joint video model as a jitted future generator, plus its VAE decoder when requested."""
    model = restore_joint_video_model(
        train_config,
        checkpoint_dir,
        mesh=mesh,
        include_decoder=include_decoder,
    )
    graphdef, state = nnx.split(model)
    bound_video_sample_kwargs = dict(video_sample_kwargs or {})

    @jax.jit
    def generate_future_latents(
        frozen_state: nnx.State,
        video_rng: at.KeyArrayLike,
        observation: _model.Observation,
    ) -> at.Float[jax.Array, "b c t h w"]:
        live_model = nnx.merge(graphdef, frozen_state)
        return live_model.generate_future_latents(
            observation,
            rng=video_rng,
            **bound_video_sample_kwargs,
        )

    decode_future_latents = None
    if include_decoder and train_config.model.video_latent_decode_mode == "obs_latents_joint":
        # Candidate futures are decoded against their request's single observation, which
        # `decode_future_frames_uint8` broadcasts and `latents_to_videos_uint8` cannot; `MotPolicy`
        # decodes the futures of a model that generates its own the same way.
        @functools.partial(jax.jit, out_shardings=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
        def decode_future_frames(
            frozen_state: nnx.State,
            future_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"],
            observation_video: at.Float[jax.Array, "1 3 observation_frames height width"],
        ) -> at.UInt8[jax.Array, "b frames height width 3"]:
            return nnx.merge(graphdef, frozen_state).decode_future_frames_uint8(future_latents, observation_video)

        def decode_shared_observation_futures(
            future_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"],
            observation: _model.Observation,
        ) -> at.UInt8[np.ndarray, "b frames height width 3"]:
            return np.asarray(decode_future_frames(state, future_latents, observation.observation_video))

        decode_future_latents = decode_shared_observation_futures
    elif include_decoder:

        def decode_future_latents_fn(
            future_latents: at.Float[jax.Array, "b c latent_frames latent_height latent_width"],
            observation: _model.Observation,
        ) -> at.UInt8[np.ndarray, "b frames height width 3"]:
            live_model = nnx.merge(graphdef, state)
            videos = live_model.latents_to_videos_uint8(
                future_latents,
                obs_video=observation.observation_video,
            )
            if len(videos) != 1:
                raise ValueError(f"Expected one composite future video, got {len(videos)} views.")
            return videos[0]

        decode_future_latents = decode_future_latents_fn

    return functools.partial(generate_future_latents, state), decode_future_latents


def resolve_serving_norm_stats(
    data_config: _config.DataConfig,
    norm_stats: dict[str, _normalize.NormStats] | None,
    *,
    source_description: str | None = None,
) -> dict[str, _normalize.NormStats] | None:
    """Resolve norm stats as loaded from disk into the stats serving normalizes with.

    Applies the data config's `norm_stats_adapter`, then, for chunk-wise-delta configs, the RAW-schema
    remap when the stats carry "actions_chunk_delta" (see `build_serving_transforms` for both on-disk
    schemas). Every consumer of a served checkpoint's stats goes through this, so a caller that
    normalizes by hand (e.g. a candidate encoder) cannot disagree with the policy's own transforms. A config that
    normalizes by the floored quantile scheme has the resolved statistics checked as training checks its own
    (`validate_quantile_scheme`) before anything is built from them: the data config is created without the
    checkpoint's statistics, so this is where an explicit `state_history` entry that scales the state is caught.
    """
    if data_config.norm_stats_adapter is not None and norm_stats is not None:
        norm_stats = data_config.norm_stats_adapter(norm_stats)
    if data_config.use_chunk_wise_delta and norm_stats is not None and "actions_chunk_delta" in norm_stats:
        norm_stats = remap_chunk_delta_norm_stats(
            norm_stats,
            source_description=source_description or f"data config with asset_id={data_config.asset_id!r}",
        )
    if data_config.quantile_scale_floor is not None:
        validate_quantile_scheme(
            clip_normalized_bounds=data_config.clip_normalized_bounds,
            norm_stats=norm_stats,
            skip_norm_mask=data_config.skip_norm_mask,
            action_history_steps=data_config.action_history_steps,
            per_dataset_norm_stats=data_config.per_dataset_norm_stats,
        )
    return norm_stats


def load_serving_data_config_and_norm_stats(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    model_config: Any | None = None,
    data_config: _config.DataConfig | None = None,
    norm_stats: dict[str, _normalize.NormStats] | None = None,
) -> tuple[_config.DataConfig, dict[str, _normalize.NormStats]]:
    """Resolve the data config and the on-disk norm stats a checkpoint is served with.

    This is what `create_trained_policy` builds its transforms from; it is public so a wrapper that
    needs the same data config and stats (to encode inputs the policy's own chain never sees) reads
    the same ones. The stats are returned as stored in the checkpoint: pass them through
    `resolve_serving_norm_stats` for the stats a transform normalizes with.
    """
    checkpoint_dir = resolve_checkpoint_dir(checkpoint_dir)
    if model_config is None:
        model_config = train_config.serving_model_config
    if model_config is None:
        raise ValueError(f"Training config {train_config.name!r} has no model to serve.")
    data_config = data_config or train_config.data.create(
        train_config.assets_dirs,
        model_config,
        load_norm_stats=False,
    )
    require_robot_model_gripper_poses(train_config, data_config, checkpoint_dir)
    require_current_token_positions(train_config, model_config, checkpoint_dir)
    if norm_stats is None:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
    return data_config, norm_stats


def build_serving_transforms(
    data_config: _config.DataConfig,
    norm_stats: dict[str, _normalize.NormStats] | None,
    *,
    repack_transforms: transforms.Group | None = None,
    default_prompt: str | None = None,
    source_description: str | None = None,
) -> tuple[list[transforms.DataTransformFn], list[transforms.DataTransformFn]]:
    """Build the input and action transform lists a served policy applies around the model.

    When the data config has a `norm_stats_adapter`, `norm_stats` is passed through it first, so a config
    whose checkpoints save stats in another schema is correct through every caller.

    The action chain is `model_transforms.outputs` (still in the model's normalized, possibly padded
    space, e.g. dropping padding dimensions), then `Unnormalize`, then `data_transforms.outputs` and
    `repack_transforms.outputs`.

    Pure function of `(data_config, norm_stats)`. When `data_config.use_chunk_wise_delta`, two
    legitimate on-disk norm-stats schemas exist and `norm_stats` may be in either one:

    - RAW schema: the direct output of `compute_norm_stats.py`, found in `assets/<asset_id>/`
      directories and launch-time asset dirs. Keys include "actions", "actions_chunk_delta", and
      "state", where "actions" is absolute-space and "actions_chunk_delta" is delta-space. This
      schema is remapped via `remap_chunk_delta_norm_stats` before constructing
      `Normalize`/`Unnormalize` (remap-then-skip-dims ordering matters — `Normalize`/`Unnormalize`
      apply `skip_dims` to whatever stats they are constructed with, so the remap must run first or
      `skip_dims` would land on the discarded plain "actions" stats instead of the
      "actions_chunk_delta" ones actually used at serving time).
    - CHECKPOINT schema: what `checkpoints.py::save_assets` writes when a training run finishes —
      it serializes `data_config.norm_stats`, the in-memory dict *after* training's
      `remap_chunk_delta_norm_stats` has already run. Keys are "actions", "next_actions",
      "next_state", "state", with no "actions_chunk_delta" key; "actions" is already delta-space
      (and equal to "next_actions"). This schema is used as-is — remapping it again would raise
      looking for an "actions_chunk_delta" key this schema never has.

    The dispatch is presence-based, not `source_description`-based: `norm_stats` is remapped iff
    it contains "actions_chunk_delta". `create_trained_policy` calls this to build the transform
    lists it wires into a `Policy`/`MotPolicy`; extracted so a test can build the exact same
    pipeline on a registered `DataConfig` and synthetic norm stats without a checkpoint on disk.

    Args:
        data_config: Resolved data config (`asset_id`, `use_chunk_wise_delta`, transform groups).
        norm_stats: Norm stats as loaded from disk, in either the RAW or CHECKPOINT schema
            described above, or None to build stats-free (identity) `Normalize`/`Unnormalize`
            transforms.
        repack_transforms: Optional transforms applied before any other input transform.
        default_prompt: Forwarded to `transforms.InjectDefaultPrompt`.
        source_description: Human-readable origin of `norm_stats`, used only in the RAW-schema
            remap's error message (unreachable in practice here, since the remap is only invoked
            once "actions_chunk_delta" has already been confirmed present). Defaults to a
            description built from `data_config.asset_id` when not supplied.
    """
    repack_transforms = repack_transforms if repack_transforms is not None else transforms.Group()
    resolved_norm_stats = resolve_serving_norm_stats(data_config, norm_stats, source_description=source_description)

    input_transforms: list[transforms.DataTransformFn] = [
        *repack_transforms.inputs,
        transforms.InjectDefaultPrompt(default_prompt),
        *data_config.data_transforms.inputs,
        transforms.Normalize(
            resolved_norm_stats,
            use_quantiles=data_config.use_quantile_norm,
            skip_dims=data_config.skip_norm_mask,
            action_history_steps=data_config.action_history_steps,
            quantile_scale_floor=data_config.quantile_scale_floor,
        ),
    ]
    # The training data loader clips after normalization when the config asks for it (see
    # data_loader.transform_dataset) — mirror it so inference matches the training pipeline.
    if data_config.clip_normalized_bounds:
        input_transforms.append(transforms.Clip(data_config.clip_normalized_bounds))
    input_transforms.extend(data_config.model_transforms.inputs)

    action_transforms: list[transforms.DataTransformFn] = [
        *data_config.model_transforms.outputs,
        transforms.Unnormalize(
            resolved_norm_stats,
            use_quantiles=data_config.use_quantile_norm,
            skip_dims=data_config.skip_norm_mask,
            quantile_scale_floor=data_config.quantile_scale_floor,
        ),
        *data_config.data_transforms.outputs,
        *repack_transforms.outputs,
    ]
    return input_transforms, action_transforms


@dataclasses.dataclass(frozen=True)
class SharedWeights:
    """What a loaded joint policy lends a second joint model served beside it on the same mesh.

    Wherever the two models' parameter paths meet outside their experts, value head and VAE, the second model's
    checkpoint must hold the same frozen weights as the policy's (two experts runs trained on one frozen trunk); the
    second model then uses the policy's arrays there instead of keeping its own copies
    (`checkpoints.restore_model`, which reads and compares the small shared leaves). A second model that
    encodes its prompts on the server must name the same `online_text_encoder` as the policy and uses the policy's
    encoder. The trunk and the text encoder are then resident once.
    """

    # The policy's whole frozen state; only the leaves at the second model's parameter paths are taken.
    params: nnx.State
    mesh: jax.sharding.Mesh
    text_encoder_config: _ltx_prompt_tokens.LtxTextEncoderConfig | None
    encode_prompt_tokens: Callable[[dict[str, Any]], dict[str, Any]] | None


def shared_weights_of(policy: _mot_policy.MotPolicy, train_config: _config.TrainConfig) -> SharedWeights:
    """The weights, mesh and prompt encoder of `policy` to lend another model; `train_config` is the config `policy`
    was loaded from, whose `online_text_encoder` names that encoder."""
    if policy.mesh is None:
        raise ValueError("Only a policy placed on a mesh can share its weights.")
    return SharedWeights(
        params=policy.frozen_state,
        mesh=policy.mesh,
        text_encoder_config=getattr(train_config.data, "online_text_encoder", None),
        encode_prompt_tokens=policy.encode_prompt_tokens,
    )


def _warm_up_prompt_token_encoder(
    encode_prompt_tokens: Callable[[dict[str, Any]], dict[str, Any]], *, max_tokens: int, num_latent_text_slots: int
) -> None:
    """Run one encode outside any mesh context at the shapes of a request (`num_latent_text_slots` slots of
    `max_tokens` tokens), so that requests reuse the encoder compiled for them."""
    warm_up_masks = np.zeros((1, num_latent_text_slots, max_tokens), dtype=bool)
    warm_up_masks[0, 0, 0] = True
    jax.block_until_ready(
        encode_prompt_tokens(
            {
                _text_embedding_lookup.TEXT_TOKEN_IDS_KEY: np.zeros((1, max_tokens), dtype=np.int32),
                _text_embedding_lookup.LATENT_TEXT_MASKS_KEY: warm_up_masks,
            }
        )
    )


def build_prompt_token_encoder(
    config: _ltx_prompt_tokens.LtxTextEncoderConfig, devices: Sequence[jax.Device], *, num_latent_text_slots: int
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """The step that encodes a request's packed prompt tokens into text features, with the training run's encoder.

    It is `OnlineLtxTextEncoder.attach_packed_text_embeddings` on a mesh of `devices` alone
    (`ltx_text_encoder.serving_text_mesh`), run tensor-parallel: the trainer's forward with the weights kept in place,
    so a prompt gets the features it was trained on up to the order of bf16 sums. It is compiled here for requests of
    `num_latent_text_slots` slots (`_warm_up_prompt_token_encoder`), and remembers its recent answers
    (`mot_policy.CachedPromptEncoder`), since a robot client repeats its prompt for many requests in a row.
    """
    encoder = _ltx_text_encoder.OnlineLtxTextEncoder(
        config, _ltx_text_encoder.serving_text_mesh(devices), tensor_parallel=True
    )
    _warm_up_prompt_token_encoder(
        encoder.attach_packed_text_embeddings,
        max_tokens=config.max_tokens,
        num_latent_text_slots=num_latent_text_slots,
    )
    return _mot_policy.CachedPromptEncoder(encoder.attach_packed_text_embeddings)


def prompt_token_encoder_for_serving(
    train_config: _config.TrainConfig,
    data_config: _config.DataConfig,
    devices: Sequence[jax.Device],
    *,
    num_latent_text_slots: int | None,
    shared_weights: SharedWeights | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """The prompt encoder a served request needs, or None when its input transforms leave the features packed.

    The input chain leaves packed tokens, not features, exactly when it holds `TokenizeLatentPrompts`; those need
    the data factory's `online_text_encoder` (with the serve host's paths) and a model that reads per-latent prompts.
    A config whose chain does not tokenize (a client that packs its own prompts, a training config served with its
    own data config) builds no encoder, whatever its factory names. With `shared_weights`, the lending policy's
    encoder is reused, and compiled for this model's slot count, when it was built from the same
    `online_text_encoder`; another encoder config is refused, since a second encoder would duplicate its weights
    beside the shared trunk.
    """
    tokenizes_prompts = any(
        isinstance(transform, _ltx_prompt_tokens.TokenizeLatentPrompts)
        for transform in data_config.data_transforms.inputs
    )
    if not tokenizes_prompts:
        return None
    online_text_encoder = getattr(train_config.data, "online_text_encoder", None)
    if online_text_encoder is None:
        raise ValueError(
            f"Config {train_config.name!r}'s input transforms pack the request's prompt tokens, but its data factory "
            "names no online_text_encoder to encode them with."
        )
    if num_latent_text_slots is None:
        raise ValueError(f"Config {train_config.name!r} packs prompt tokens for a model that reads one prompt.")
    if shared_weights is not None:
        if shared_weights.encode_prompt_tokens is None:
            raise ValueError(
                f"Config {train_config.name!r} encodes its prompts with {online_text_encoder}, but the policy it "
                "shares weights with builds no prompt encoder."
            )
        if shared_weights.text_encoder_config != online_text_encoder:
            raise ValueError(
                f"Config {train_config.name!r} encodes its prompts with {online_text_encoder}, but the policy it "
                f"shares weights with encodes them with {shared_weights.text_encoder_config}."
            )
        _warm_up_prompt_token_encoder(
            shared_weights.encode_prompt_tokens,
            max_tokens=online_text_encoder.max_tokens,
            num_latent_text_slots=num_latent_text_slots,
        )
        return shared_weights.encode_prompt_tokens
    return build_prompt_token_encoder(online_text_encoder, devices, num_latent_text_slots=num_latent_text_slots)


def serving_policy_metadata(train_config: _config.TrainConfig) -> dict[str, Any] | None:
    """The metadata a served policy publishes: the config's own, and, for a server that builds each latent's prompt
    from a prompt schedule (it publishes a `prompt_schedule_protocol`), the SHA-256 of the `tokenizer.json` it tokenizes
    with. A client counts the text rows of its plan with its own tokenizer and checks that it is this one.

    The digest is read from the serve host's encoder path, which only the serving data factory names, so it cannot be
    part of the config's static metadata.
    """
    metadata = train_config.policy_metadata
    if not metadata or "prompt_schedule_protocol" not in metadata:
        return metadata
    online_text_encoder = getattr(train_config.data, "online_text_encoder", None)
    if online_text_encoder is None:
        raise ValueError(
            f"Config {train_config.name!r} publishes a prompt_schedule_protocol but its data factory names no "
            "online_text_encoder, so there is no tokenizer to publish."
        )
    tokenizer = _ltx_prompt_tokens.prompt_tokenizer(online_text_encoder)
    return {**metadata, _ltx_prompt_tokens.PROMPT_TOKENIZER_SHA256_METADATA_KEY: tokenizer.file_sha256()}


def action_only_request_keys(policy_metadata: Mapping, value_metadata: Mapping) -> frozenset[str]:
    """The request keys of the expert-history segments in the policy's `expert_history_contract` that the value
    model's contract lacks: a request built for the policy carries them, and the value model reads none of them."""
    value_kinds = {segment["kind"] for segment in value_metadata["expert_history_contract"]["segments"]}
    return frozenset(
        key
        for segment in policy_metadata["expert_history_contract"]["segments"]
        if segment["kind"] not in value_kinds
        for key in (*segment["rows"], segment["echo_key"], segment["is_pad_key"])
    )


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    video_sample_kwargs: dict[str, Any] | None = None,
    future_generator_config: _config.TrainConfig | None = None,
    future_generator_checkpoint_dir: pathlib.Path | str | None = None,
    enable_diagnostic_future_generation: bool = False,
    default_prompt: str | None = None,
    norm_stats: dict[str, _normalize.NormStats] | None = None,
    data_config: _config.DataConfig | None = None,
    batch_size: int | None = None,
    mesh: jax.sharding.Mesh | None = None,
    inference_fsdp_devices: int = 1,
    inference_tensor_devices: int = 1,
    shared_weights: SharedWeights | None = None,
    rng: at.KeyArrayLike | None = None,
) -> _mot_policy.MotPolicy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: Keyword arguments for `sample_actions`.
        video_sample_kwargs: The kwargs to pass to the video-generation stage (`generate_future_latents`),
            independent of `sample_kwargs`. `MotPolicy` raises if it is supplied for a policy that builds no video
            stage. An `identical_observation_group_size` entry also sets the policy's batch-group size.
        future_generator_config: Full-depth joint video model config used to generate futures for a
            partial-depth `dataset_t0` action expert that cannot generate its own.
        future_generator_checkpoint_dir: Step directory paired with
            `future_generator_config`.
        enable_diagnostic_future_generation: Construct the MoT future sampler for diagnostic calls
            even when generated futures do not condition the policy.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        data_config: Optional already-resolved data config. This is useful when a joint training
            config serves one dataset-specific transform pipeline.
        batch_size: Optional fixed model-row batch size used by the returned policy.
        mesh: Execution mesh, for a caller that serves several models in one process on meshes it owns. The
            weights are restored through it. Without one, the mesh is built from the two sizes below.
        inference_fsdp_devices: Size of the serving mesh's FSDP axis, over which the model's weights are sharded
            FSDP-style (see `policy.make_inference_mesh`).
        inference_tensor_devices: Size of the serving mesh's tensor axis, over which those weights are split
            by attention heads and FFN width. With both sizes 1, the weights are replicated on every device.
        shared_weights: A loaded joint policy's weights and prompt encoder, for a joint config whose checkpoint
            holds the same frozen trunk (`SharedWeights`). The model is placed on the lender's mesh, which `mesh`
            may only repeat.
        rng: Initial sampling key, restored on policy reset. Defaults to key zero.

    """
    repack_transforms = repack_transforms if repack_transforms is not None else transforms.Group()
    model_config = train_config.serving_model_config
    if model_config is None:
        raise ValueError(
            f"Training config {train_config.name!r} has no model that can generate actions or score them for inference."
        )
    future_generator_args_set = future_generator_config is not None or future_generator_checkpoint_dir is not None
    if future_generator_args_set and (future_generator_config is None or future_generator_checkpoint_dir is None):
        raise ValueError("future_generator_config and future_generator_checkpoint_dir must be provided together.")
    if shared_weights is not None:
        if mesh is not None and mesh is not shared_weights.mesh:
            raise ValueError("A model that shares a policy's weights runs on that policy's mesh.")
        mesh = shared_weights.mesh
    if mesh is not None and (inference_fsdp_devices != 1 or inference_tensor_devices != 1):
        raise ValueError("Pass either `mesh` or the inference_fsdp_devices / inference_tensor_devices sizes, not both.")
    inference_mesh = mesh
    if inference_mesh is None:
        inference_mesh = _policy.make_inference_mesh(inference_fsdp_devices, inference_tensor_devices)
    # The model's data axis is the serving mesh's batch axis, which the visible devices and the FSDP and tensor
    # sizes fix: with weights replicated on two devices, each holds one classifier-free guidance row.
    model_config = dataclasses.replace(
        model_config, ici_data_parallelism=int(inference_mesh.shape[_sharding.BATCH_AXIS])
    )
    train_config = dataclasses.replace(train_config, model=model_config)
    value_only = not model_config.predict_actions

    restore_config = train_config
    if model_config.backbone.vae_include_decoder and not enable_diagnostic_future_generation:
        model_config = dataclasses.replace(
            model_config, backbone=dataclasses.replace(model_config.backbone, vae_include_decoder=False)
        )
        restore_config = dataclasses.replace(train_config, model=model_config)

    checkpoint_dir = resolve_checkpoint_dir(checkpoint_dir)
    require_current_token_positions(train_config, model_config, checkpoint_dir)

    logging.info("Loading model...")
    if not checkpoint_dir.name.isdigit():
        raise ValueError(
            f"Restoration requires a step directory named with its integer checkpoint step; got {checkpoint_dir}."
        )
    params_dtype = jnp.bfloat16 if model_config.dtype == "bfloat16" else jnp.float32
    model = _checkpoints.restore_model(
        restore_config,
        str(checkpoint_dir.parent),
        int(checkpoint_dir.name),
        inference_mesh,
        jax.random.key(0),
        params_dtype=params_dtype,
        shared_params=None if shared_weights is None else shared_weights.params,
    )
    # Action sampling caches an observation-only main-backbone pass. Restore with the
    # training layout so checkpoint shapes match, then disable candidate-action tokens so
    # that pass can omit candidate actions.
    if getattr(model.backbone, "candidate_action_token_layout", None) == "actions_and_readout":
        model.backbone.candidate_action_token_layout = "none"
    data_config, norm_stats = load_serving_data_config_and_norm_stats(
        restore_config, checkpoint_dir, model_config=model_config, data_config=data_config, norm_stats=norm_stats
    )

    input_transforms, action_transforms = build_serving_transforms(
        data_config,
        norm_stats,
        repack_transforms=repack_transforms,
        default_prompt=default_prompt,
        source_description=f"{checkpoint_dir}/assets/{data_config.asset_id}",
    )

    resolved_sample_kwargs = dict(sample_kwargs or {})

    generate_future_latents = None
    decode_future_latents = None
    if future_generator_config is not None:
        assert future_generator_checkpoint_dir is not None
        if model_config.expert_video_conditioning != "dataset_t0":
            raise ValueError(
                "A separate future generator is only consumed when expert_video_conditioning='dataset_t0'."
            )
        generator_model_config = future_generator_config.model
        assert_future_generator_geometry_matches(model_config, generator_model_config)
        require_robot_model_gripper_poses(
            future_generator_config,
            future_generator_config.data.create(
                future_generator_config.assets_dirs, generator_model_config, load_norm_stats=False
            ),
            resolve_checkpoint_dir(future_generator_checkpoint_dir),
        )
        generate_future_latents, decode_future_latents = _load_future_generator(
            future_generator_config,
            future_generator_checkpoint_dir,
            mesh=inference_mesh,
            video_sample_kwargs=video_sample_kwargs,
            include_decoder=enable_diagnostic_future_generation,
        )
    # The serving twins whose prompts the server builds hold the encoder that encodes them.
    encoder_devices = list(inference_mesh.devices.flat)
    encode_prompt_tokens = prompt_token_encoder_for_serving(
        train_config,
        data_config,
        encoder_devices,
        num_latent_text_slots=model_config.num_latent_text_slots,
        shared_weights=shared_weights,
    )
    # An external generator has `video_sample_kwargs` baked in already, so only the group size
    # they name still has to reach the policy's batch checks.
    return _mot_policy.MotPolicy(
        model,
        rng=rng,
        transforms=input_transforms,
        action_transforms=action_transforms,
        sample_kwargs=resolved_sample_kwargs,
        video_sample_kwargs=None if generate_future_latents is not None else video_sample_kwargs,
        enable_diagnostic_future_generation=enable_diagnostic_future_generation,
        generate_future_latents=generate_future_latents,
        decode_future_latents=decode_future_latents,
        metadata=serving_policy_metadata(train_config),
        mesh=inference_mesh,
        batch_size=batch_size,
        identical_observation_group_size=(video_sample_kwargs or {}).get("identical_observation_group_size", 1),
        value_only=value_only,
        encode_prompt_tokens=encode_prompt_tokens,
    )
