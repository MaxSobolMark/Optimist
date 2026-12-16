"""MolmoAct2 Bimanual-YAM data loading and live YAM inference."""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import override

from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import model_data_spec as _model_data_spec
from optimist_core import video_observation as _video_observation
from optimist_core import yam_inputs
import optimist_core.image_view_config as image_view_config
import optimist_core.text_embedding_lookup as _text_embedding_lookup
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces
from optimist_data.data_config import ACTION_QUANTILE_SCALE_FLOOR
from optimist_data.data_config import DataConfig
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_config import NormalizationScheme
from optimist_data.data_config import resolve_image_view_offsets
from optimist_data.data_config import validate_normalization_scheme
from optimist_data.data_config import validate_quantile_scheme
from optimist_data.data_configs import shared
from optimist_data.data_configs.lerobot_base import DiscoverableLeRobotDataConfig
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

MOLMO_YAM_PROMPT_OVERRIDES: tuple[tuple[str, str], ...] = (
    *(
        (source_prompt, "Pick up sponge, scrub each plate, rinse, and stack clean plates on the side.")
        for source_prompt in (
            "Pick up sponge.",
            "Pick up sponge from tray.",
            "Pick up sponge from water.",
            "Pick up sponge from water tray.",
        )
    ),
    ("Place cups in rack.", "Place cups, plates, and utensils into the dishwasher rack."),
    ("Place cup in dishwasher.", "Place cups, plates, and utensils into the dishwasher rack."),
    *(
        (source_prompt, 'Move the blocks to spell "AI2" on the table.')
        for source_prompt in (
            "Spell out Ai2",
            "spell out AI2",
            'Move blocks to spell "AI2" by arranging them in sequence on the table.',
            'Move blocks to spell "AI2" by picking and placing them in order.',
            'Move blocks to spell "AI2" by picking and placing them in sequence.',
            "Move blocks to spell \"AI2\" by positioning 'A', 'I', and '2' blocks in sequence on the table.",
            "Move blocks to spell \"AI2\" by positioning 'A', 'I', and '2' blocks in sequence.",
            'Move blocks to spell "AI2" on the table.',
            'Move blocks to spell "AI2" using both arms, adjusting positions as needed.',
            'Move blocks to spell "AI2" using both arms.',
            'Move blocks to spell "AI2" using red and blue blocks, then push remaining blocks aside.',
            'Move blocks to spell "AI2" using red and blue blocks.',
            'Move blocks to spell "AI2" using red, blue, and green blocks.',
            'Move blocks to spell "AI2" using red, blue, and white blocks.',
            'Move blocks to spell "AI2" using red, blue, and yellow blocks.',
            'Move blocks to spell "AI2" using red, white, and blue blocks.',
            'Move blocks to spell "AI2" using robotic arm.',
            'Move blocks to spell "AI2" using robotic arms.',
            'Move blocks to spell "AI2" using the robot arm.',
            'Move blocks to spell "AI2" using the robotic arm\'s gripper.',
            'Move blocks to spell "AI2" using the robotic arm.',
            "Move blocks to spell AI2 on the table.",
            "Move blocks to spell AI2 using both arms.",
            "Move blocks to spell AI2 using red A, blue I, and blue 2 blocks.",
            "Move blocks to spell AI2 using red A, red I, and blue 2 blocks.",
            "Move blocks to spell AI2 using red A, red I, and blue 2.",
            "Move blocks to spell AI2 using red, red, and blue blocks.",
            "Move blocks to spell AI2 using robotic arms.",
            "Move blocks to spell AI2, adjusting positions as needed.",
            "Move blocks to spell AI2, aligning them in a row.",
            "Move blocks to spell AI2, ensuring correct alignment and order on the table.",
            "Move blocks to spell AI2, ensuring correct alignment and orientation of each block.",
            "Move blocks to spell Ai2 on the table.",
            'Move the blocks to spell "AI2" by arranging them in the correct order on the table.',
            "Move the blocks to spell \"AI2\" by picking up and placing the 'A', 'I', and '2' blocks in sequence.",
            'Move the blocks to spell "AI2" by picking up and placing them in the correct order on the table.',
            'Move the blocks to spell "AI2" by picking up and placing them in the correct order.',
            "Move the blocks to spell \"AI2\" by placing the 'A', 'I', and '2' blocks in sequence.",
            'Move the blocks to spell "AI2" by placing them in the correct order on the table.',
            "Move the blocks to spell \"AI2\" by positioning the 'A', 'I', and '2' blocks in sequence on the table.",
            "Move the blocks to spell \"AI2\" by positioning the 'A', 'I', and '2' blocks in sequence.",
            'Move the blocks to spell "AI2" by positioning them in the correct order on the table.',
            'Move the blocks to spell "Ai2" by arranging them in the correct order.',
            "Move the blocks to spell AI2 by picking up and placing them in the correct order.",
            "Move the blocks to spell AI2 using the red A, red I, and blue 2 blocks.",
            "Move the blocks to spell AI2 using the robotic arms.",
            'Move the blocks to spell out "AI2" by arranging them in the correct order on the table.',
            'Move the blocks to spell out "AI2" using the robot arm\'s grippers.',
            'Move the blocks to spell out "AI2" using the robot arm.',
            'Move the blocks to spell out "AI2" using the robotic arm.',
            'Move the blocks to spell out "AI2" using the robotic arms.',
            "Move the blocks to spell out AI2 using the robotic arms.",
            "Move the red 'A' block next to the blue '2' block, then place the red 'I' block between them.",
            "Move the red 'A' block next to the blue 'I' block, then place the blue '2' block beside them.",
            "Move the red 'A' block to the center, then place the blue 'I' block next to it, and finally position the blue '2' block beside the 'I' block.",
            "Move the red 'A' block to the center, then place the red 'I' block next to it, and finally position the blue '2' block beside them.",
            "Move the red 'A' block to the left, then place the red 'I' block next to it, and finally position the blue '2' block beside the 'I' block.",
            "Move the red 'A' block to the left, then place the red 'I' block next to it, and finally position the blue '2' block to the right.",
            "Move the red 'A' block to the left, then push the blue 'I' block next to it. Finally, slide the blue '2' block to complete the sequence \"AI2\".",
            "Move the red 'A' block to the left, then push the red 'I' block next to it, and finally place the blue '2' block beside them.",
            "Move the red 'A' block to the left, then the red 'I' block next to it, and finally the blue '2' block to complete \"AI2\".",
            "Move the red 'A' block, then the orange 'I' block, and finally the blue '2' block to spell \"AI2\".",
            "Move the red 'A' block, then the red 'I' block, and finally the blue '2' block to spell AI2.",
            "Move the red 'A' block, then the red 'I' block, and finally the blue '2' block to spell out \"AI2\".",
            "Move the red 'A' block, then the white 'I' block, and finally the blue '2' block to spell \"AI2\" on the table.",
            "Move the red 'A' block, then the white 'I' block, and finally the blue '2' block to spell \"AI2\".",
            "Move the red A block, then the red I block, and finally the blue 2 block to spell AI2.",
            'Move the red block with "A" to the left, then place the blue block with "2" next to it.',
            "Move the red block with 'A' to the center, then place the blue block with '2' next to it.",
            "Move the red block with 'A' to the center, then place the blue block with 'I' next to it.",
            "Move the red block with 'A' to the left, then place the blue block with '2' next to it.",
            "Move the red block with 'A' to the left, then place the blue block with 'I' next to it, and finally position the blue block with '2' beside the 'I' block.",
            "Move the red block with 'A' to the left, then place the blue block with 'I' next to it, and finally position the blue block with '2' beside the 'I'.",
            "Move the red block with 'A' to the left, then place the blue block with 'I' next to it, and finally position the blue block with '2' beside them.",
            "Move the red block with 'A' to the left, then place the blue block with 'I' next to it, and finally position the green block with '2' beside them.",
            "Move the red block with 'A' to the left, then place the blue block with 'I' next to it, and finally position the yellow block with '2' beside them.",
            "Move the red block with 'A' to the left, then the red block with 'I' next to it, and finally the blue block with '2' to complete the sequence.",
            "Move the red block with 'A', the white block with 'I', and the blue block with '2' to spell AI2.",
            "Move the red block with 'A', then the red block with 'I', and finally the blue block with '2' to spell \"AI2\".",
            "Move the red block with 'A', then the red block with 'I', and finally the blue block with '2' to spell 'AI2'.",
            "Pick blocks A, I, and 2, then arrange them to spell AI2.",
            "Pick up blocks with letters A, I, and 2, then arrange them in order.",
            "Pick up blocks with letters A, I, and 2, then arrange them to spell AI2.",
            "Pick up blocks with letters A, I, and 2, then place them in order.",
            "Pick up blocks with letters A, I, and number 2, then arrange them in order.",
            "Pick up blocks with letters A, I, and number 2, then arrange them to spell AI2.",
            "Pick up the 'A' block, place it down, then pick up 'I' and '2' blocks to spell AI2.",
            "Pick up the 'A' block, place it, then pick up 'I' and '2' blocks to spell AI2.",
            "Pick up the block with 'A', place it, then pick up 'I' and '2' to spell 'AI2'.",
            "Pick up the red 'A' block, place it down, then pick up the blue 'I' block and place it next to 'A'.",
            "Pick up the red block with 'A', place it down, then pick up the blue block with '1' and place it next to 'A'.",
            "Pick up the red block with 'A', place it down, then pick up the blue block with 'I', and finally the blue block with '2'.",
            "Pick up the red block with 'A', place it down, then pick up the blue block with 'I', place it next to 'A', and finally pick up the blue block with '2', place it next to 'I'.",
            "Pick up the red block with 'A', place it down, then pick up the red block with 'I' and place it next to 'A'.",
            "Pick up the red block with 'A', place it down. Pick up the blue block with 'I', place it next to 'A'. Pick up the blue block with '2', place it next to 'I'.",
            "Pick up the red block with 'A', place it down. Pick up the red block with 'I', place it next to 'A'. Pick up the blue block with '2', place it next to 'I'.",
            "Pick up the red block with 'A', place it, then pick up 'I' and '2' blocks to spell AI2.",
            "Pick up the red block with 'A', place it, then pick up the blue block with 'I', place it, and finally pick up the blue block with '2' and place it.",
        )
    ),
)


@dataclasses.dataclass(frozen=True)
class MolmoYamLeRobotDataConfig(DiscoverableLeRobotDataConfig):
    """LeRobot v3.0 pipeline for MolmoAct2-BimanualYAM.

    Routes through `lerobot_rl_dataset.BaseLeRobotRlDataset` via
    `lerobot_dataset_class="molmo_yam"`. State and action are the dataset's flat 14D joint-space
    vectors (`observation.state` / `action`), read by the base loader's defaults. The
    video-prediction path here pairs with `JointVideoModelConfig` and reads the
    in-tree composite mp4s assembled by `scripts/composite_molmo_yam_tpu_stream.py`.
    """

    dataset_kind = "molmo_yam"
    repo_id: str = "molmo_yam"

    image_size: int = 224
    max_num_demos: int | None = None

    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Drop the `prediction_video` view for consumers that read only `observation_video`: value-only
    # validation, and action experts that never attend the future-frame stream.
    drop_prediction_video_views: bool = False

    # Read the in-tree composites (`<root>/videos/composite_<H>x<W>/...`). The dataset ships no
    # per-camera mp4s, so this must stay True for any image-view path.
    composite_videos: bool = True

    # Project the raw 14D joint state/action to the 16D bimanual EEF layout via YAM forward
    # kinematics before any unified mapping. Required for the EEF unified-space (co-training) path;
    # left off for the flat-14D video-prediction / VAE-latent precompute path.
    apply_forward_kinematics: bool = False

    # Keep the action chunks in raw joints while forward kinematics projects the state (see
    # `MolmoYamLeRobotDataset`); requires `apply_forward_kinematics`.
    joint_space_actions: bool = dataclasses.field(
        default=False, metadata={"dataset_cache_key": "omit_if_default", "factory_identity": "omit_if_default"}
    )

    # Surface each episode's rich annotation (meta/tasks_annotated.parquet) as the per-frame prompt
    # instead of the 34 coarse base tasks. Pairs with text embeddings encoded over the same strings.
    use_annotated_prompts: bool = False

    # Canonical corrections for underspecified Molmo-YAM prompts. Each replacement prompt must be
    # present in any configured precomputed text-embedding store. Pass an empty tuple to opt out.
    prompt_overrides: tuple[tuple[str, str], ...] = MOLMO_YAM_PROMPT_OVERRIDES

    # Terminals always come from meta/episode_terminal_frames.parquet to exclude delayed endings.
    # rl_mode=True computes demonstration-success MC returns and emits the RL transition schema.
    # False selects the BC schema; both modes exclude starts after the per-episode terminal.
    rl_mode: bool = False
    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping | None = None
    unified_state_mapping: state_action_spaces.ActionSpaceMapping | None = None

    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return explicit dataset specs, or discover MolmoAct2-BimanualYAM datasets under discover_root by split."""
        if self.datasets:
            return self.datasets
        assert self.discover_root is not None
        from optimist_data.molmo_yam_lerobot_dataset import discover_molmo_yam_specs

        return discover_molmo_yam_specs(
            self.discover_root, split=self.discover_split, composite_videos=self.composite_videos
        )

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Image views actually decoded and forwarded through the repack."""
        if not self.drop_prediction_video_views:
            return self.image_views
        return tuple(view_config for view_config in self.image_views if view_config.output_key != "prediction_video")

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the MolmoAct2-BimanualYAM composite-video LeRobot DataConfig, emitting RL transitions in rl_mode."""
        effective_image_views = resolve_image_view_offsets(self._effective_image_views(), model_config)
        # rl_mode emits the RL transition (reward / next_* / mc_return); BC emits only the
        # current-frame state/action. The camera triple is positional: cam_0 = top, cam_1 = left
        # wrist, cam_2 = right wrist.
        if self.rl_mode:
            repack_mapping: dict = shared.rl_transition_repack_mapping(include_fps=True)
        else:
            repack_mapping = {"state": "observation/state", "actions": "actions", "prompt": "prompt", "fps": "fps"}
        if self.image_views:
            repack_mapping.update(shared.image_view_repack_entries(effective_image_views))
        else:
            repack_mapping.update(shared.positional_camera_repack_entries(include_next=self.rl_mode))
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(repack_mapping)])

        data_transform_inputs: list[_transforms.DataTransformFn] = []
        if self.text_embeddings_dir is not None:
            data_transform_inputs.extend(
                shared.prompt_text_embedding_inputs(self.text_embeddings_dir, self.text_embedding_manifest)
            )
        data_transforms = _transforms.Group(inputs=data_transform_inputs)

        model_transform_inputs: list[_transforms.DataTransformFn] = []
        if not self.image_views:
            model_transform_inputs.append(_transforms.ResizeImages(self.image_size, self.image_size))
        model_transforms = _transforms.Group(inputs=model_transform_inputs)

        asset_id = self.resolve_asset_id()
        norm_stats = self.load_norm_stats_or_none(assets_dirs, asset_id, load_norm_stats=load_norm_stats)

        return DataConfig(
            repo_id=self.repo_id,
            asset_id=asset_id,
            norm_stats=norm_stats,
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            use_quantile_norm=False,
            rl_mode=self.rl_mode,
            discount=self.discount,
            reward_scale=self.reward_scale,
            reward_bias=self.reward_bias,
            lerobot_dataset_class="molmo_yam",
            lerobot_datasets=self.resolve_datasets(),
            image_views=effective_image_views,
            policy_input_image_views=self.resolve_policy_input_image_views(effective_image_views),
            max_num_demos=self.max_num_demos,
            unified_action_space_mapping=self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            molmo_yam_apply_forward_kinematics=self.apply_forward_kinematics,
            molmo_yam_joint_space_actions=self.joint_space_actions,
            molmo_yam_use_annotated_prompts=self.use_annotated_prompts,
            molmo_yam_prompt_overrides=self.prompt_overrides,
            molmo_yam_use_episode_terminal_frames=True,
            target_image_size=(self.image_size, self.image_size),
            skip_subtask_instructions=self.skip_subtask_instructions,
            keep_subtask_instructions=self.keep_subtask_instructions,
            static_clip_filter=self.static_clip_filter,
        )


@dataclasses.dataclass(frozen=True)
class YamMotInferenceDataConfig(DataConfigFactory):
    """Build joint video model inputs from live YAM broker observations, with no dataset behind them.

    The client computes 16D bimanual gripper poses from the robot's joints using the rig's calibration.
    `YamMotInputs` maps the poses to the unified state space. The output transforms convert the model's
    chunk-wise deltas back to absolute unified actions.

    With `text_embeddings_dir`, prompt embeddings come from that precomputed store, replacing any the
    request carries. Without it, every request must carry `text_embeddings` and `text_embeddings_mask`,
    encoded by the caller, and `allowed_prompts` must be None.
    For a model with `num_latent_text_slots` they must also carry the packed per-latent prompts
    (`latent_text_masks` and `latent_text_slots`), which `ValidateLatentTextInputs` checks against the model's layout
    before anything else reads them.

    With `online_text_encoder`, requests carry only the episode `prompt` and, optionally, a `prompt_schedule` of
    timed prompts (`{"start_s", "end_s", "prompt"}` windows on the request's clock, the current frame at 0). The
    server then builds what training would have given the model: each latent's prompt by the training loader's rule
    (`text_embedding_lookup.ScheduledLatentPrompts`, at `latent_prompt_fps` and skipping `skip_latent_prompts`), the
    packed token buffer by training's own `TokenizeLatentPrompts`, and, in `MotPolicy`, the features by training's own
    encoder. Every reply then carries the prompts and slots read (`EchoLatentPromptSlots`). The experts read slot 0,
    the episode prompt. `history_reads_current_step_slot` accepts the layout of recipes whose history latents read the
    step at frame 0, which is not slot 0 unless that step is the episode prompt (or no step covers frame 0).

    A video model trained with each sample's prompt set to the step at its start frame, with the experts reading
    another prompt, is served with `video_leading_prompt="start_frame_step"` (the leading latents read the step at the
    current frame) and the guards that keep the experts' prompt out of the video: `forbid_slot_zero_latents` (no latent
    reads slot 0 under a schedule), `forbid_prompt_overflow` (a prompt with no slot or rows is an error, not a latent
    that reads another's) and `expert_prompt_skip` (texts that are refused as the request's prompt).

    A video model and experts trained on one string for both (the now/next prompts) are served with
    `one_prompt_for_every_latent`: the request's prompt is what every latent reads, and a `prompt_schedule` is accepted
    only when it brings no other text.

    The first input transform, `yam_inputs.ValidateHistoryRequest`, checks the request's history against the
    contract `yam_inputs.expert_history_serving_contract` builds for the served model, which the server also
    publishes as `expert_history_contract`. For experts that read a UMI state history (`expert_history.state`), the
    request carries the gripper poses of the past ticks at the model's lags and their pad mask, which this config
    turns into the unified `state_history`; the normalization and clip of the state then apply to it as in training.

    `create_trained_policy` supplies the resolved normalization statistics saved beside the weights,
    so serving uses the exact statistics from training without consulting this config's asset path.
    """

    repo_id: str | None = None
    asset_id: str = "joint"
    text_embeddings_dir: str | None = None
    text_embedding_manifest: str = "prompts.json"

    # Declared, not used: serving builds only the observation composite, never a prediction video.
    # `TrainConfig` requires an action-conditioned model's `prediction_video_offsets` to match a
    # "prediction_video" view here, because during training a mismatch would compute the eligibility
    # mask against a different temporal layout than the dataset emits. Carrying the model's own
    # layout satisfies that invariant truthfully rather than by disabling the model's flag, which
    # would change its token layout and no longer describe the served weights.
    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    unified_state_mapping: state_action_spaces.ActionSpaceMapping = state_action_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D
    unified_action_space_mapping: state_action_spaces.ActionSpaceMapping = (
        state_action_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D
    )
    action_space_spec: state_action_spaces.StateActionSpaceSpec = (
        state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    )
    state_space_spec: state_action_spaces.StateActionSpaceSpec = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC
    # Grippers stay in the canonical [0, 1] their per-dataset scalar_affine produced; only the other
    # dims are z-scored. Must match the served checkpoint's training config.
    skip_norm_mask: dict[str, tuple[int, ...]] | None = dataclasses.field(
        default_factory=lambda: {"actions": (18, 19), "state": (14, 15)}
    )

    # Resolution each camera is reduced to before `YamMotInputs` composites it. See the field of the
    # same name on `YamMotInputs`.
    source_frame_size: tuple[int, int] | None = yam_inputs.MOLMO_YAM_SOURCE_FRAME_SIZE

    # Bounds the normalized inputs are clipped to after `Normalize`, as the training loader does for a
    # checkpoint trained with `clip_normalized_bounds`. None leaves them unclipped, which is what the
    # served checkpoints that trained without a clip need.
    clip_normalized_bounds: dict[str, tuple[float, float]] | None = None

    # How the served checkpoint's actions were normalized (see `JointLeRobotDataConfig.normalization_scheme`); must
    # match its training config.
    normalization_scheme: NormalizationScheme = dataclasses.field(
        default="zscore", metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Prompts a request may carry, a subset of the embedding store's manifest; None accepts the whole manifest.
    allowed_prompts: tuple[str, ...] | None = None

    # Steps per second of the action chunks the served model was trained on (what its loader resampled to), for
    # a caller that conditions a video model on action windows and must state their rate. None when unknown.
    action_fps: float | None = None

    # Tiling of the composite `YamMotInputs` builds; must be the `tile_layout` of the views the
    # served model trained on.
    tile_layout: _video_observation.TileLayout = "fastwam"

    # Steps of executed actions before the current frame each request carries (see
    # `yam_inputs.YamActionHistoryInputs`), for a flow expert that reads an action history; 0 for one that does not.
    # With `commanded_action_groups` (the unified action groups the training chunks took from the commanded
    # actions), both must match the served model's training config.
    action_history_steps: int = 0
    commanded_action_groups: tuple[str, ...] = ()

    # The Gemma 4 text encoder the server encodes the request's prompts with, which must be the training run's
    # (`DataConfig.online_text_encoder` of its video model) apart from where its files are. The model must read
    # per-latent prompts, and the config no prompt store.
    online_text_encoder: _ltx_prompt_tokens.LtxTextEncoderConfig | None = None
    # Frame rate of the dataset whose step tables prompted the training run: the rate the loader rounds each latent's
    # frame offsets to whole frames at. Required with `online_text_encoder`.
    latent_prompt_fps: float | None = None
    # Prompts the training run's loader treated as no prompt (an exact match), so frames that carry them give a latent
    # nothing to vote for.
    skip_latent_prompts: tuple[str, ...] = ()
    # Accept history latents that all read one slot, not only slot 0 (see `ValidateLatentTextInputs`).
    history_reads_current_step_slot: bool = False
    # What the latents that find no usable frame read (see `text_embedding_lookup.leading_prompt_from_schedule`).
    video_leading_prompt: _text_embedding_lookup.VideoLeadingRule = "episode_prompt"
    forbid_slot_zero_latents: bool = False
    forbid_prompt_overflow: bool = False
    expert_prompt_skip: tuple[str, ...] = ()
    # For a model trained with one string in the experts' slot and in every latent (the now/next prompts): every latent
    # reads the request's prompt, and a `prompt_schedule` is refused unless it brings no other text (see
    # `text_embedding_lookup.ScheduledLatentPrompts`).
    one_prompt_for_every_latent: bool = False
    # For experts trained on YAM's commanded joints (`action_space_spec` is `YAM_JOINT_ACTION_SPEC`, the arm joints as
    # deltas against the measured joints, the grippers absolute): requests also carry the measured joints
    # (`yam_inputs.YamJointChunkReference`), and the reply's actions are absolute joint targets, the predicted deltas
    # added onto them. The state the model reads stays the request's gripper poses.
    joint_actions: bool = False

    def __post_init__(self) -> None:
        validate_normalization_scheme(self.normalization_scheme)
        if self.joint_actions:
            if self.action_space_spec != state_action_spaces.YAM_JOINT_ACTION_SPEC:
                raise ValueError("joint_actions serves experts whose action space is YAM_JOINT_ACTION_SPEC.")
            if self.action_history_steps:
                raise ValueError("joint_actions has no executed-action history: its chunks are not unified actions.")

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        if self.online_text_encoder is None and (
            self.latent_prompt_fps is not None
            or self.skip_latent_prompts
            or self.video_leading_prompt != "episode_prompt"
            or self.forbid_slot_zero_latents
            or self.forbid_prompt_overflow
            or self.expert_prompt_skip
            or self.one_prompt_for_every_latent
        ):
            raise ValueError(
                "latent_prompt_fps, skip_latent_prompts and the video_leading_prompt, forbid_slot_zero_latents, "
                "forbid_prompt_overflow, expert_prompt_skip and one_prompt_for_every_latent rules apply only with an "
                "online_text_encoder."
            )
        if self.forbid_slot_zero_latents and self.video_leading_prompt != "start_frame_step":
            raise ValueError(
                "forbid_slot_zero_latents needs video_leading_prompt='start_frame_step': latents that find no usable "
                "frame would otherwise read the experts' prompt, slot 0, by design."
            )
        if self.online_text_encoder is not None and self.text_embeddings_dir is not None:
            raise ValueError("online_text_encoder and text_embeddings_dir are two sources of prompt features; set one.")

        data_transform_inputs: list[_transforms.DataTransformFn] = [
            yam_inputs.ValidateHistoryRequest(
                yam_inputs.expert_history_serving_contract(
                    model_config, commanded_action_groups=self.commanded_action_groups
                )
            ),
            yam_inputs.YamMotInputs(
                composite_height=model_config.pixel_height,
                composite_width=model_config.pixel_width,
                state_mapping=self.unified_state_mapping,
                source_frame_size=self.source_frame_size,
                tile_layout=self.tile_layout,
                state_history_lag_seconds=(
                    None
                    if model_config.expert_history.state is None
                    else model_config.expert_history.state.layout.row_lags
                ),
            ),
        ]
        if self.joint_actions:
            data_transform_inputs.append(yam_inputs.YamJointChunkReference())
        if self.action_history_steps:
            # The delta to the current state needs the state `YamMotInputs` builds.
            data_transform_inputs += [
                yam_inputs.YamActionHistoryInputs(
                    num_steps=self.action_history_steps,
                    chunk_mapping=state_action_spaces.achieved_action_mapping(
                        self.unified_state_mapping,
                        self.unified_action_space_mapping,
                        commanded_action_groups=self.commanded_action_groups,
                    ),
                ),
                _transforms.ChunkWiseDeltaActions(
                    action_space=self.action_space_spec, state_space=self.state_space_spec
                ),
            ]
        if self.text_embeddings_dir is not None:
            data_transform_inputs.extend(
                shared.prompt_text_embedding_inputs(
                    self.text_embeddings_dir, self.text_embedding_manifest, allowed_prompts=self.allowed_prompts
                )
            )
        elif self.allowed_prompts is not None:
            raise ValueError(
                "allowed_prompts needs text_embeddings_dir: client-encoded prompts are not looked up, so there is "
                "no prompt to check."
            )
        elif self.online_text_encoder is not None:
            data_transform_inputs.extend(
                shared.online_prompt_transforms(
                    model_config,
                    online_text_encoder=self.online_text_encoder,
                    latent_prompt_fps=self.latent_prompt_fps,
                    skip_latent_prompts=self.skip_latent_prompts,
                    history_reads_current_step_slot=self.history_reads_current_step_slot,
                    video_leading_prompt=self.video_leading_prompt,
                    forbid_slot_zero_latents=self.forbid_slot_zero_latents,
                    forbid_prompt_overflow=self.forbid_prompt_overflow,
                    expert_prompt_skip=self.expert_prompt_skip,
                    one_prompt_for_every_latent=self.one_prompt_for_every_latent,
                )
            )
        elif model_config.num_latent_text_slots is not None:
            data_transform_inputs.append(
                _transforms.ValidateLatentTextInputs(
                    num_slots=model_config.num_latent_text_slots,
                    num_latents=len(model_config.latent_covered_offsets),
                    num_history_latents=model_config.num_obs_latents,
                    history_prompts=model_config.latent_text_history_prompts,
                    prompts_per_sample=model_config.latent_text_prompts_per_sample,
                    history_reads_one_slot=self.history_reads_current_step_slot,
                )
            )

        # A value-only model samples no actions, so there is nothing to turn back into absolute actions.
        data_transform_outputs: list[_transforms.DataTransformFn] = []
        if model_config.predict_actions and self.joint_actions:
            data_transform_outputs.append(
                _transforms.InverseChunkWiseDeltaActions(
                    action_space=self.action_space_spec,
                    state_space=state_action_spaces.YAM_JOINT_STATE_SPEC,
                    reference_key=yam_inputs.CHUNK_DELTA_REFERENCE_KEY,
                )
            )
        elif model_config.predict_actions:
            data_transform_outputs.append(
                _transforms.InverseChunkWiseDeltaActions(
                    action_space=self.action_space_spec,
                    state_space=self.state_space_spec,
                )
            )

        model_transform_inputs: list[_transforms.DataTransformFn] = []
        video_input_dtype = model_config.raw_video_input_dtype
        if video_input_dtype is not None:
            model_transform_inputs.append(_transforms.CastRawVideoInputs(video_input_dtype))

        norm_stats = self.load_norm_stats_or_none(
            assets_dirs, self.asset_id, load_norm_stats=load_norm_stats, use_chunk_wise_delta=False
        )
        use_quantile_norm = self.normalization_scheme == "quantile"
        if use_quantile_norm:
            validate_quantile_scheme(
                clip_normalized_bounds=self.clip_normalized_bounds,
                norm_stats=norm_stats,
                skip_norm_mask=self.skip_norm_mask,
                action_history_steps=self.action_history_steps,
            )
        return DataConfig(
            repo_id=self.repo_id,
            asset_id=self.asset_id,
            norm_stats=norm_stats,
            repack_transforms=_transforms.Group(),
            data_transforms=_transforms.Group(inputs=data_transform_inputs, outputs=data_transform_outputs),
            model_transforms=_transforms.Group(inputs=model_transform_inputs),
            use_quantile_norm=use_quantile_norm,
            quantile_scale_floor=ACTION_QUANTILE_SCALE_FLOOR if use_quantile_norm else None,
            skip_norm_mask=self.skip_norm_mask,
            clip_normalized_bounds=self.clip_normalized_bounds,
            action_fps=self.action_fps,
            unified_action_space_mapping=None if self.joint_actions else self.unified_action_space_mapping,
            unified_state_mapping=self.unified_state_mapping,
            use_chunk_wise_delta=True,
            action_space_spec=self.action_space_spec,
            state_space_spec=self.state_space_spec,
            action_history_steps=self.action_history_steps,
        )
