"""Multi-dataset joint training data config factories."""

import dataclasses
import hashlib
import json
import pathlib
from typing import Any, Literal, get_args, override

import etils.epath as epath

from optimist_core import ltx_prompt_tokens as _ltx_prompt_tokens
from optimist_core import model_data_spec as _model_data_spec
import optimist_core.image_view_config as image_view_config
import optimist_core.text_embedding_lookup as _text_embedding_lookup
import optimist_core.transforms as _transforms
import optimist_core.unified_state_action_spaces as state_action_spaces
import optimist_data.argus_step_tables as _argus_step_tables
from optimist_data.data_config import ACTION_QUANTILE_SCALE_FLOOR
from optimist_data.data_config import DataConfig
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_config import NormalizationScheme
from optimist_data.data_config import field_omitted_at_default
from optimist_data.data_config import resolve_image_view_offsets
from optimist_data.data_config import validate_normalization_scheme
from optimist_data.data_config import validate_quantile_scheme
from optimist_data.data_configs import shared
from optimist_data.data_configs.agibot import AgiBotWorldLeRobotDataConfig
from optimist_data.data_configs.lerobot_base import SKIP_SUBTASK_INSTRUCTIONS
from optimist_data.data_configs.lerobot_base import select_policy_input_image_views
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.data_configs.worldengine import WORLDENGINE_REPO_ID
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# =============================================================================
# Joint Dataset Configuration for Multi-Dataset Training
# =============================================================================


@dataclasses.dataclass(frozen=True)
class JointLeRobotSubSpec:
    """One sub-dataset's config inside a `JointLeRobotDataConfig`.

    `factory` is a single-dataset DataConfigFactory (e.g. `RoboCoinLeRobotDataConfig`,
    `AgiBotWorldLeRobotDataConfig`) whose `create()` produces the per-sub DataConfig
    used to build the underlying dataset. The factory's own transforms — repack,
    normalize, model — are discarded: the joint factory builds one combined
    pipeline that runs uniformly over samples from any sub-dataset. The sub's
    `unified_action_space_mapping` / `unified_state_mapping` (set on the factory
    via its native fields) ensures all sub-datasets emit the same output schema.
    """

    factory: DataConfigFactory
    weight: float = 1.0
    # Per-sub start-frame stride. None inherits the joint default.
    start_stride: int | None = None
    # Rewritten-prompt variants for this sub's prompts: a JSON map from source prompt to
    # `[canonical, paraphrase, ...]` (see `text_embedding_lookup.PromptVariantSampler`). This sub's
    # `factory.text_embeddings_dir` must then hold the embeddings of the variants rather than of the source
    # prompts. Every sub of a joint config that sets it must name the same file, and a dataset may not appear
    # both in a sub that sets it and in one that does not, since samples are routed by `dataset_id`.
    prompt_variants_path: str | None = None
    # Dataset-id prefixes of this sub's datasets whose prompts have no variants in `prompt_variants_path`, e.g. parts
    # added to a dataset after its variants were written. Their samples keep their own prompts, as samples of subs
    # without `prompt_variants_path` do. Every prefix must name at least one of the sub's datasets.
    prompt_variant_free_dataset_prefixes: tuple[str, ...] = ()
    # Unified action groups (e.g. ("left_gripper", "right_gripper")) whose action loss this sub's samples skip,
    # because the dataset gives no usable target for them, e.g. gripper "commands" that are only the next measured
    # opening. The loader clears them in each sample's `action_mask`, which the joint model's action loss reads. Each
    # group must be filled by the dataset's action mapping and must not belong to an absent arm.
    unscored_action_groups: tuple[str, ...] = ()


CommandedActionDelays = Literal["built_in", "measured"]


# The step tables (`<name>.npz` under `argus_step_tables_dir`, named by `argus_step_table_name`) that prompt a dataset's
# episodes: Argus play-by-play for AgiBot World (plus Flora subtasks for its 2026 parts), AgiBot Beta, MolmoYAM, ABC,
# and RoboMIND 2.0, Flora subtasks for WorldEngine, FineART and RealSource, and the release's
# own timed steps for Human-1M.
STEP_TABLE_DATASET_KINDS = (
    "agibot_beta",
    "agibot_world",
    "molmo_yam",
    "abc",
    "worldengine",
    "robomind2",
    "fineart",
    "realsource",
    "human_1m",
)


def step_table_name(sub_data_config: DataConfig) -> str | None:
    """The name a step table of `sub_data_config`'s episodes has (`<name>.npz` under a step tables directory): its
    `lerobot_dataset_class`, or None for a dataset without a LeRobot loader. For every dataset with step tables this is
    its factory's `dataset_kind`.

    WorldEngine and ABC also use the MolmoYAM loader, so they are told apart by repo id and `abc_subtask_prompts`.
    """
    table_name = sub_data_config.lerobot_dataset_class
    if table_name == "molmo_yam":
        if sub_data_config.repo_id == WORLDENGINE_REPO_ID:
            table_name = "worldengine"
        elif sub_data_config.abc_subtask_prompts:
            table_name = "abc"
    return table_name


def argus_step_table_name(sub_data_config: DataConfig) -> str | None:
    """The name of the step table (`<name>.npz` under `argus_step_tables_dir`) that can prompt `sub_data_config`'s
    episodes, or None if its dataset is not one of `STEP_TABLE_DATASET_KINDS`."""
    name = step_table_name(sub_data_config)
    return name if name in STEP_TABLE_DATASET_KINDS else None


_RESOLVED_DATASETS_FORMAT_VERSION = 1


def _is_omitted_from_factory_identity(factory: DataConfigFactory, field: dataclasses.Field) -> bool:
    marker = field.metadata.get("factory_identity")
    if marker is not None and marker != "omit_if_default":
        raise ValueError(
            f"Unsupported factory_identity marker {marker!r} on {type(factory).__qualname__}.{field.name}; "
            'expected "omit_if_default".'
        )
    return field_omitted_at_default(factory, field, "factory_identity")


def _factory_identity(factory: DataConfigFactory) -> str:
    """Hash the settings that determine which datasets the factory resolves.

    A root-based factory with no discovery root takes its explicit specs as inputs, including the episode selection.
    Clearing those specs would leave it without a source. For discovery, preserve the empty tuple in existing hashes.

    It hashes the text of the factory's `repr`, except that a field marked
    `metadata={"factory_identity": "omit_if_default"}` is left out while it equals its default. A field added with
    that marker therefore leaves the identity of every factory that does not set it as it was before the field
    existed, so a resolved-datasets file written then still reads; setting the field changes the identity.
    """
    if hasattr(factory, "datasets") and (not hasattr(factory, "discover_root") or factory.discover_root is not None):
        factory = dataclasses.replace(factory, datasets=())
    shown_fields = ", ".join(
        f"{field.name}={getattr(factory, field.name)!r}"
        for field in dataclasses.fields(factory)
        if field.repr and not _is_omitted_from_factory_identity(factory, field)
    )
    return hashlib.sha256(f"{type(factory).__qualname__}({shown_fields})".encode()).hexdigest()


def write_resolved_datasets(data: "JointLeRobotDataConfig", path: str) -> None:
    """Resolve every sub-dataset's specs (discovering them under each factory's root) and write them to `path`,
    with each factory's identity, for `JointLeRobotDataConfig.resolved_datasets_path`."""
    subs = []
    for sub_spec in data.sub_datasets:
        factory: Any = sub_spec.factory
        subs.append(
            {
                "factory": type(factory).__name__,
                "factory_identity": _factory_identity(factory),
                "datasets": [dataclasses.asdict(spec) for spec in factory.resolve_datasets()],
            }
        )
    epath.Path(path).write_text(json.dumps({"format_version": _RESOLVED_DATASETS_FORMAT_VERSION, "subs": subs}))


def read_resolved_datasets(
    data: "JointLeRobotDataConfig", path: str
) -> tuple[tuple[lerobot_rl_dataset.LeRobotDatasetSpec, ...], ...]:
    """Every sub-dataset's specs from a file `write_resolved_datasets` wrote for these same sub-dataset factories."""
    content = json.loads(epath.Path(path).read_text())
    if content["format_version"] != _RESOLVED_DATASETS_FORMAT_VERSION:
        raise ValueError(f"{path} has resolved-datasets format {content['format_version']}.")
    if len(content["subs"]) != len(data.sub_datasets):
        raise ValueError(f"{path} resolves {len(content['subs'])} sub-datasets, the mix has {len(data.sub_datasets)}.")
    resolved = []
    for sub_index, (sub_spec, entry) in enumerate(zip(data.sub_datasets, content["subs"], strict=True)):
        if entry["factory_identity"] != _factory_identity(sub_spec.factory):
            raise ValueError(
                f"{path} was resolved for another {entry['factory']} at sub-dataset {sub_index}; rebuild it from "
                "this config."
            )
        resolved.append(
            tuple(
                lerobot_rl_dataset.LeRobotDatasetSpec(
                    **{
                        key: tuple(value) if key == "keep_episode_indices" and value is not None else value
                        for key, value in spec.items()
                    }
                )
                for spec in entry["datasets"]
            )
        )
    return tuple(resolved)


@dataclasses.dataclass(frozen=True)
class JointLeRobotDataConfig(DataConfigFactory):
    """Mixes multiple LeRobot sub-datasets into one joint training stream.

    Each sub-dataset is built via its own factory's `create()`. Its dataset-construction
    settings are retained, while its transform pipeline is replaced by one shared pipeline
    over the concatenated stream. Norm stats are loaded from this factory's
    `assets.assets_dir` and apply to every sample uniformly in the unified output space.
    Per-sub mixing weights drive the joint dataset's balanced sampler.

    Requirements on the sub-factories:
      - Each must produce outputs in a common schema (state shape, action shape,
        image keys) — typically via per-sub `unified_action_space_mapping` /
        `unified_state_mapping`.
      - Each must produce a compatible `image_views` shape (same `output_key`s,
        composite dims, offsets). The joint repack mapping forwards those keys
        directly; mismatches will surface as KeyError or shape mismatch at batch
        time.
      - Latent-backed video inputs require every sub to resolve to a compatible store,
        either through the joint default or a per-sub override. Stored and raw prediction
        inputs cannot be mixed.
    """

    # `repo_id` becomes the leaf directory under `<assets_dir>/<asset_id_or_repo>/`
    # where compute_norm_stats writes its output. Set to "joint" so the on-disk
    # output path matches the AssetsConfig.asset_id callers will typically set
    # ("joint" too), and the production config's `assets.assets_dir + asset_id`
    # resolves to the same GCS location.
    repo_id: str = "joint"

    sub_datasets: tuple[JointLeRobotSubSpec, ...] = ()

    discount: float = 0.99
    reward_scale: float = 1.0
    reward_bias: float = 0.0

    use_chunk_wise_delta: bool = False
    # Subtract each sample's `chunk_delta_reference` (the current frame in the action layout, which YAM loaders with
    # `joint_space_actions` emit) instead of its state, for actions that live in another space than the state.
    chunk_delta_reference: bool = False
    action_space_spec: state_action_spaces.StateActionSpaceSpec = (
        state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_ACTION_SPEC
    )
    state_space_spec: state_action_spaces.StateActionSpaceSpec = state_action_spaces.UNIFIED_BIMANUAL_EEF_16D_STATE_SPEC

    # Cap on episodes streamed per sub during norm-stats compute. None = all.
    # Reduce to (say) 500 for a fast first-pass over very large mixes; training
    # is unaffected.
    sub_max_episodes_for_norm_stats: int | None = None

    # Override of the RoboCOIN sub-factory's `val_only_repos` field. Surfacing
    # here lets users override the held-out RoboCOIN repo set from the CLI
    # (`--data.robocoin_val_only_repos foo bar baz`) without writing through
    # tyro's tuple-of-dataclass path, which doesn't expose nested factory
    # fields cleanly. Empty tuple defers to whatever the RoboCOIN sub-factory
    # has set (typically the module-level `VAL_ONLY_REPOS` default).
    # Type is tuple[str, ...] not frozenset[str] | None because tyro's CLI
    # auto-flagging is robust on tuples but has rough edges on
    # `frozenset[str] | None` (the Union[..., None] confuses parsing).
    robocoin_val_only_repos: tuple[str, ...] = ()

    # Same pattern for AgiBot: override the held-out task-id set via
    # `--data.agibot_val_only_task_ids task_3705 task_4224 ...`. Empty tuple
    # defers to the AgiBot sub-factory's default (typically
    # `AGIBOT_VAL_ONLY_TASK_IDS`).
    agibot_val_only_task_ids: tuple[str, ...] = ()

    image_size: int = 224

    # Common image_views passed through the joint repack mapping. Each sub
    # factory should declare its OWN per-sub `image_views` (with sub-specific
    # camera_layout); the joint factory only needs the `output_key`s present
    # here so repack knows which keys to forward.
    image_views: tuple[image_view_config.ImageViewConfig, ...] = ()

    # Output keys of source-specific image views passed directly to the policy. Positional-camera
    # policies leave this empty; video-action policies name their observation views explicitly.
    policy_input_image_view_keys: tuple[str, ...] = ()

    # Drop the `prediction_video` view for consumers that read only `observation_video` (value-only
    # validation, action experts that never attend the future-frame stream), propagated to every
    # sub factory.
    drop_prediction_video_views: bool = False

    # Random per-camera crop applied before each sub-dataset tiles its image views, propagated to
    # every sub-dataset. Every sub-dataset must then decode per-camera videos, each camera at the size
    # its tile and narrowest crop window need, in place of the sub-factory's square `image_size`.
    # None disables it.
    camera_crop: image_view_config.CameraCropConfig | None = None

    # Default start-frame subsampling stride for subs without an override. 1 keeps every frame;
    # set >1 to match a strided store's transition grid without attaching the store.
    start_stride: int = 1

    # Separate action horizon used only by video conditioning. The policy/value
    # action horizon remains model_config.action_horizon.
    video_conditioning_action_horizon: int | None = None

    # Exclude episodes from the training sample index when their frame count exceeds this duration
    # multiplied by the dataset FPS, rounded to the nearest frame. None disables the filter.
    max_episode_length_seconds: float | None = None

    # Train on achieved rather than commanded actions in every sub-dataset: each action chunk is the
    # measured state at the following frames, re-encoded into the unified action space. Changes the
    # action distribution, so it needs its own norm stats.
    achieved_actions: bool = False
    # Unified action groups that keep the commanded action under `achieved_actions`, propagated to
    # every sub-dataset.
    commanded_action_groups: tuple[str, ...] = ()
    # Number of reached poses before the current one that every sub-dataset emits as `action_history` (see
    # `DataConfig.action_history_steps`); 0 disables it.
    action_history_steps: int = 0

    # How the model's state-history lags map onto each sub-dataset's native frames, propagated to every sub-dataset
    # (see `DataConfig.state_history_lag_rounding`). "nearest_frame" lets datasets whose rate does not carry the lags
    # stay in the mix at the cost of at most half a frame of error; "exact" raises for them.
    state_history_lag_rounding: lerobot_rl_dataset.StateHistoryLagRounding = dataclasses.field(
        default="exact", metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Exact subtask-instruction strings to drop, propagated to every sub-dataset.
    # Each sub filters against its own instruction source (RoboCOIN subtask slots,
    # AgiBot per-frame prompt); a string only present in one sub filters only it.
    # Defaults to the shared blocklist; set to () to keep them.
    skip_subtask_instructions: tuple[str, ...] = SKIP_SUBTASK_INSTRUCTIONS

    # Exact subtask-instruction strings training is restricted to (the allowlist), propagated to
    # every sub-dataset the same way. A sub carrying none of them keeps no frames, which is what
    # scoping a joint run to one task family means.
    keep_subtask_instructions: tuple[str, ...] = ()

    # Dataset-name namespaces that remain in the joint stream for video/action training but do
    # not contribute to the value objective. Names come from each leaf's `LeRobotDatasetSpec.name`.
    value_loss_excluded_dataset_prefixes: tuple[str, ...] = ()

    # Retain truncated transitions for video/action training and mask only their value loss.
    # Without this opt-in, LeRobot value datasets reject truncations during construction.
    mask_value_loss_on_truncation: bool = False

    text_embedding_manifest: str = "prompts.json"
    uncond_embedding_file: str = "uncond.npy"

    # How sub-datasets with `prompt_variants_path` pick a prompt variant: "sample" draws one per sample
    # (training augmentation); "canonical" always uses the house-style rewrite.
    prompt_variant_mode: _text_embedding_lookup.PromptVariantMode = "sample"

    # Directory of Argus play-by-play step tables (`<dataset>.npz`, see `optimist_data.argus_step_tables`). With
    # per-latent prompts, the episodes of `STEP_TABLE_DATASET_KINDS` the tables label take their steps as prompts,
    # verbatim (see `BaseLeRobotRlDataset.attach_argus_step_table`); other episodes keep theirs. The "Argus" steps of
    # this mix are this directory's, whichever labeller made them: some of its tables hold Flora's earlier labels or a
    # release's own steps.
    argus_step_tables_dir: str | None = None
    # Step tables (by name, see `argus_step_table_name`) whose steps are led by the arm they describe, e.g.
    # "right arm: grasp blanket corner"; each must carry `step_arms`.
    argus_step_arm_prefix_tables: frozenset[str] = frozenset()
    # Step tables whose labelled episodes prompt each sample with the episode's task caption (`StepTable.captions`)
    # instead of the dataset's prompt, e.g. AgiBot Beta's "Fold shorts" rather than its subtask labels.
    argus_step_caption_prompt_tables: frozenset[str] = frozenset()
    # The step tables (by name, see `argus_step_table_name`) of `argus_step_tables_dir` that prompt their datasets.
    argus_step_tables: frozenset[str] = dataclasses.field(
        default=frozenset(STEP_TABLE_DATASET_KINDS), metadata={"dataset_cache_key": "omit_if_default"}
    )
    # Directory of step tables of Flora's subtask labels, and the tables of it (by name, see `step_table_name`) that
    # prompt their datasets like the Argus tables do. In an episode both an Argus and a Flora table label, each sample
    # draws Flora's steps with probability `flora_step_probability` and the Argus steps otherwise (see
    # `BaseLeRobotRlDataset.attach_flora_step_table`).
    flora_step_tables_dir: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    flora_step_tables: frozenset[str] = dataclasses.field(
        default=frozenset(), metadata={"dataset_cache_key": "omit_if_default"}
    )
    flora_step_probability: float | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # Train every sub-dataset's value on returns toward the end of the Flora step each frame works toward, in place of
    # its own returns (see `BaseLeRobotRlDataset.use_flora_step_returns`). Every sub-dataset needs a Flora step table
    # (checked by `with_step_prompting`).
    flora_step_returns: bool = dataclasses.field(default=False, metadata={"dataset_cache_key": "omit_if_default"})
    # Directory of the relabelled goals of the Flora step tables (`<table>.npz`, see `argus_step_tables.StepGoals`).
    # When set, every sample carries the transition toward the goal its now/next prompt names, and some are relabelled
    # with a goal their clip does not reach (see `BaseLeRobotRlDataset.use_flora_goal_transitions`). Needs
    # `flora_step_returns`, `now_next_prompts`, no `argus_step_tables_dir`, and a goals file for every Flora step
    # table of the mix.
    flora_step_goals_dir: str | None = None
    # Give every latent, and each sample's prompt, one text naming the step the sample's start frame works toward and
    # the step after it, "Now: <step>. Next: <next step>.", from the steps the sample draws; samples of episodes no
    # step table labels keep their own prompt for every latent (see `BaseLeRobotRlDataset.use_now_next_prompts`).
    now_next_prompts: bool = dataclasses.field(default=False, metadata={"dataset_cache_key": "omit_if_default"})
    # Leave the "Next: <next step>." part out of the now/next prompts, so that each reads "Now: <step>." alone. With
    # relabelled goals (`flora_step_goals_dir`), a relabelled "Now" beside its sample's own "Next" would give the
    # relabelling away in the text.
    now_prompts_without_next: bool = False
    # Which step those prompts name for a frame before the first step, between steps or in a step the instruction
    # filters drop: "toward_next_step" (the default) names the step the frame works toward, the next to
    # start; "covering_step_only" names none, so the sample falls back to the other table's steps and then to its own
    # prompt, as the video model trained. Not combined with `flora_step_returns`, whose targets
    # follow the first rule (see `lerobot_rl_dataset.NowNextStepRule`).
    now_next_step_rule: lerobot_rl_dataset.NowNextStepRule = dataclasses.field(
        default=lerobot_rl_dataset.DEFAULT_NOW_NEXT_STEP_RULE, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # A file written by `write_resolved_datasets` (by the rolling-fragment catalog build) holding every sub-dataset's
    # resolved dataset specs; `create` then reads its specs from it instead of discovering them under each factory's
    # root, which takes thousands of GCS listings and reads per process.
    resolved_datasets_path: str | None = dataclasses.field(
        default=None, metadata={"dataset_cache_key": "omit_if_default"}
    )
    # Encode prompts with this Gemma 4 text encoder on the accelerator instead of reading `text_embeddings_dir`
    # stores: the loader packs each sample's prompt tokens (`ltx_prompt_tokens.TokenizeLatentPrompts`), and the latent
    # producer, or the trainer when it reads no latent queue, encodes them. Needs per-latent prompts and sub-datasets
    # without `text_embeddings_dir`.
    online_text_encoder: _ltx_prompt_tokens.LtxTextEncoderConfig | None = None

    clip_normalized_bounds: dict[str, tuple[float, float]] = dataclasses.field(
        default_factory=lambda: {
            "state": (-5.0, 5.0),
            "actions": (-5.0, 5.0),
            "next_state": (-5.0, 5.0),
            "next_actions": (-5.0, 5.0),
        }
    )

    # Per-key action/state dim indices to leave UNnormalized (passed to `Normalize`/`Unnormalize`
    # as `skip_dims`; the next_ fields follow, see `transforms._SKIP_DIMS_SOURCE_KEYS`). e.g. keep
    # the already-canonical [0,1] grippers out of the z-score. None = normalize everything.
    skip_norm_mask: dict[str, tuple[int, ...]] | None = None

    # How every action-like key of the config is normalized. "zscore" is the default. "quantile" centers each
    # dimension on the middle of its q01-to-q99 range and divides by half that range, floored at
    # `ACTION_QUANTILE_SCALE_FLOOR`; it needs the whole state left unnormalized (the state's statistics are the identity
    # under `skip_norm_mask`) and every action-like clip bound at `ACTION_QUANTILE_CLIP_BOUND`, and its latent bundles
    # are stamped with the scheme so that a trainer refuses bundles of the other one.
    normalization_scheme: NormalizationScheme = dataclasses.field(
        default="zscore", metadata={"dataset_cache_key": "omit_if_default"}
    )

    # Where each dataset's commanded-gripper delay comes from. "built_in" leaves every spec's `commanded_action_delay_s`
    # unset, so each loader reads its gripper command at its own built-in delay (AgiBot Beta's
    # `COMMANDED_GRIPPER_DELAY_SECONDS`, none elsewhere). "measured" sets each spec's delay to its factory's measured
    # one (`DataConfigFactory.commanded_action_delay_seconds`), so that every dataset's gripper command leads the
    # fingers' motion in the video by the same time; that needs `achieved_actions` with `commanded_action_groups`, and
    # without them every spec's delay is none, as it is for a sub-dataset whose absent arms leave it no commanded
    # gripper.
    commanded_action_delays: CommandedActionDelays = dataclasses.field(
        default="built_in", metadata={"dataset_cache_key": "omit_if_default"}
    )

    def with_step_prompting(self, sub_data_config: DataConfig) -> DataConfig:
        """`sub_data_config` prompted by the Argus and Flora step tables of its dataset that this mix names, with the
        Flora table's relabelled goals when the mix has a `flora_step_goals_dir`, and with this mix's
        `now_next_prompts`, `now_prompts_without_next` and `flora_step_returns`. Raises ValueError if Flora step
        returns would leave it without a Flora step table."""
        table = step_table_name(sub_data_config)
        if self.argus_step_tables_dir is not None and table in self.argus_step_tables:
            sub_data_config = dataclasses.replace(
                sub_data_config,
                argus_step_table_path=f"{self.argus_step_tables_dir.rstrip('/')}/{table}.npz",
                argus_step_arm_prefixes=table in self.argus_step_arm_prefix_tables,
                argus_step_caption_prompts=table in self.argus_step_caption_prompt_tables,
            )
        if self.flora_step_tables_dir is not None and table in self.flora_step_tables:
            assert self.flora_step_probability is not None
            sub_data_config = dataclasses.replace(
                sub_data_config,
                flora_step_table_path=f"{self.flora_step_tables_dir.rstrip('/')}/{table}.npz",
                flora_step_probability=self.flora_step_probability,
                flora_step_goals_path=(
                    None
                    if self.flora_step_goals_dir is None
                    else f"{self.flora_step_goals_dir.rstrip('/')}/{table}.npz"
                ),
            )
        elif self.flora_step_returns:
            raise ValueError(
                "flora_step_returns trains every sub-dataset's value on its Flora steps, but the mix's Flora step "
                f"tables do not include {table!r}."
            )
        return dataclasses.replace(
            sub_data_config,
            now_next_prompts=self.now_next_prompts,
            now_next_step_rule=self.now_next_step_rule,
            now_prompts_without_next=self.now_prompts_without_next,
            flora_step_returns=self.flora_step_returns,
        )

    def step_table_names(self) -> frozenset[str]:
        """The names (see `step_table_name`) of the step tables that prompt this mix's datasets."""
        argus_tables = self.argus_step_tables if self.argus_step_tables_dir is not None else frozenset()
        return argus_tables | self.flora_step_tables

    def __post_init__(self) -> None:
        """Validate joint configuration invariants."""
        validate_normalization_scheme(self.normalization_scheme)
        if self.commanded_action_delays not in get_args(CommandedActionDelays):
            raise ValueError(
                f"commanded_action_delays must be one of {get_args(CommandedActionDelays)}, got "
                f"{self.commanded_action_delays!r}."
            )
        for field_name, tables in (
            ("argus_step_arm_prefix_tables", self.argus_step_arm_prefix_tables),
            ("argus_step_caption_prompt_tables", self.argus_step_caption_prompt_tables),
        ):
            if tables and self.argus_step_tables_dir is None:
                raise ValueError(f"{field_name} needs argus_step_tables_dir.")
            if unknown_tables := tables - set(STEP_TABLE_DATASET_KINDS):
                raise ValueError(f"{field_name} names unknown step tables {sorted(unknown_tables)}.")
        if unknown_tables := self.argus_step_tables - set(STEP_TABLE_DATASET_KINDS):
            raise ValueError(f"argus_step_tables names unknown step tables {sorted(unknown_tables)}.")
        if (self.flora_step_tables_dir is not None) != bool(self.flora_step_tables):
            raise ValueError("flora_step_tables_dir and flora_step_tables must be set together.")
        if (self.flora_step_tables_dir is None) != (self.flora_step_probability is None):
            raise ValueError("flora_step_tables_dir and flora_step_probability must be set together.")
        if unknown_tables := self.flora_step_tables - set(_argus_step_tables.DATASET_NAMES):
            raise ValueError(f"flora_step_tables names unknown step tables {sorted(unknown_tables)}.")
        if self.flora_step_probability is not None and not 0.0 <= self.flora_step_probability <= 1.0:
            raise ValueError(f"flora_step_probability must be in [0, 1], got {self.flora_step_probability}.")
        if self.flora_step_returns and not self.mask_value_loss_on_truncation:
            raise ValueError(
                "flora_step_returns keeps frames after an episode's last Flora step out of the value loss through "
                "`value_target_valid`; enable mask_value_loss_on_truncation."
            )
        if self.flora_step_goals_dir is not None and not (
            self.flora_step_returns and self.now_next_prompts and self.argus_step_tables_dir is None
        ):
            raise ValueError(
                "flora_step_goals_dir relabels the step each sample's now/next prompt names and rewards its end: it "
                "needs flora_step_returns and now_next_prompts, and no argus_step_tables_dir."
            )
        if self.now_prompts_without_next and not self.now_next_prompts:
            raise ValueError("now_prompts_without_next shortens the now/next prompts: it needs now_next_prompts.")
        if self.now_next_prompts and self.argus_step_caption_prompt_tables:
            raise ValueError(
                "Now/next prompts replace each sample's prompt, so argus_step_caption_prompt_tables must be empty."
            )
        if self.now_next_step_rule not in get_args(lerobot_rl_dataset.NowNextStepRule):
            raise ValueError(
                f"now_next_step_rule must be one of {get_args(lerobot_rl_dataset.NowNextStepRule)}, "
                f"got {self.now_next_step_rule!r}."
            )
        if self.now_next_step_rule != lerobot_rl_dataset.DEFAULT_NOW_NEXT_STEP_RULE and not self.now_next_prompts:
            raise ValueError(f"now_next_step_rule={self.now_next_step_rule!r} needs now_next_prompts.")
        if self.now_next_step_rule == "covering_step_only" and self.flora_step_returns:
            raise ValueError(
                "flora_step_returns follows the rule that a frame between steps works toward the next one, so it "
                "cannot combine with now_next_step_rule='covering_step_only'."
            )
        # A single sub is a degenerate joint (ConcatDataset of one).
        if len(self.sub_datasets) < 1:
            raise ValueError(f"JointLeRobotDataConfig requires at least 1 sub-dataset; got {len(self.sub_datasets)}.")
        if self.start_stride <= 0:
            raise ValueError(f"start_stride must be positive, got {self.start_stride}.")
        if self.video_conditioning_action_horizon is not None and self.video_conditioning_action_horizon <= 0:
            raise ValueError(
                "video_conditioning_action_horizon must be positive when set, got "
                f"{self.video_conditioning_action_horizon}."
            )
        action_group_names = {group.name for group in self.action_space_spec.dimensions}
        for sub_spec in self.sub_datasets:
            sub_name = type(sub_spec.factory).__name__
            if sub_spec.start_stride is not None and sub_spec.start_stride <= 0:
                raise ValueError(
                    f"Per-sub start_stride must be positive when set, got {sub_spec.start_stride} for {sub_name}."
                )
            if unknown_groups := sorted(set(sub_spec.unscored_action_groups) - action_group_names):
                raise ValueError(
                    f"{sub_name}'s unscored_action_groups {unknown_groups} are not groups of the action space "
                    f"({sorted(action_group_names)})."
                )
            if sub_spec.prompt_variant_free_dataset_prefixes and sub_spec.prompt_variants_path is None:
                raise ValueError(f"{sub_name} sets prompt_variant_free_dataset_prefixes without prompt_variants_path.")
            absent_arms = sub_spec.factory.absent_arms()
            if unknown_arms := sorted(set(absent_arms) - set(state_action_spaces.ARMS)):
                raise ValueError(f"{sub_name} names unknown absent arms {unknown_arms}.")
            if set(absent_arms) == set(state_action_spaces.ARMS):
                raise ValueError(f"{sub_name} declares both arms absent.")
            if overlap := sorted(
                group.name
                for arm in absent_arms
                for group in self.action_space_spec.arm_groups(arm)
                if group.name in sub_spec.unscored_action_groups
            ):
                raise ValueError(
                    f"{sub_name} lists absent-arm groups {overlap} in unscored_action_groups; absent arms are skipped "
                    "by the action loss already."
                )
        if self._has_absent_arms() and not self.achieved_actions:
            raise ValueError("Absent arms need achieved_actions, whose chunks the unified state mapping fills.")

    def _forwards_action_mask(self) -> bool:
        """Whether the shared repack forwards each sample's `action_mask`: some sub skips the action loss on some
        groups (unscored groups or absent arms)."""
        return any(sub_spec.unscored_action_groups for sub_spec in self.sub_datasets) or self._has_absent_arms()

    def _has_absent_arms(self) -> bool:
        """Whether any sub records nothing for one arm, so every sample carries its `arm_present`."""
        return any(sub_spec.factory.absent_arms() for sub_spec in self.sub_datasets)

    def _prompt_variants_path(self) -> str | None:
        """The one variants file shared by every sub-dataset that rewrites its prompts, if any does."""
        paths = {sub_spec.prompt_variants_path for sub_spec in self.sub_datasets} - {None}
        if len(paths) > 1:
            raise ValueError(f"Joint config {self.repo_id!r} mixes prompt variants files {sorted(paths)}.")
        return paths.pop() if paths else None

    def _effective_image_views(self) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Image views retained by the shared model-facing repack."""
        if self.drop_prediction_video_views:
            return tuple(v for v in self.image_views if v.output_key != "prediction_video")
        return self.image_views

    def _chunk_delta_spaces(self) -> dict[str, Any]:
        """Arguments of the chunk-wise delta transforms: what the chunks are relative to, and its layout."""
        if self.chunk_delta_reference:
            return {
                "action_space": self.action_space_spec,
                "state_space": self.action_space_spec,
                "reference_key": "chunk_delta_reference",
            }
        return {"action_space": self.action_space_spec, "state_space": self.state_space_spec}

    def _base_repack_mapping(
        self,
        *,
        sub_rl_mode: bool,
        include_latent_prompts: bool = False,
        include_state_history: bool = False,
        state_history_pad_key: str | None = None,
        include_chunk_delta_reference: bool = False,
    ) -> dict[str, str | dict[str, str]]:
        """Return the shared repack schema for the effective sub-loader mode.

        `sub_rl_mode` is the sub-loaders' mode, not this config's: the joint `DataConfig.rl_mode`
        stays True so the loader yields batch dicts, while BC sub-loaders emit no value-target keys
        for the repack to map. `include_latent_prompts` keeps the sub-loaders' per-latent prompts and
        `include_state_history` their past states, plus the mask of the lags before an episode start under
        `state_history_pad_key`, which a state history always comes with. `include_chunk_delta_reference` keeps the
        reference that chunk-wise deltas subtract in place of the state.
        """
        mapping: dict[str, str | dict[str, str]] = (
            shared.rl_transition_repack_mapping(include_fps=True)
            if sub_rl_mode
            else shared.bc_transition_repack_mapping(include_fps=True)
        )
        if self.image_views:
            mapping.update(shared.image_view_repack_entries(self._effective_image_views()))
        else:
            mapping.update(shared.positional_camera_repack_entries(include_next=sub_rl_mode))
        if self.video_conditioning_action_horizon is not None:
            mapping["video_conditioning_actions"] = "video_conditioning_actions"
        if self.action_history_steps:
            mapping["action_history"] = "action_history"
            mapping["action_history_is_pad"] = "action_history_is_pad"
        if self._forwards_action_mask():
            mapping["action_mask"] = "action_mask"
        if self._has_absent_arms():
            mapping["arm_present"] = "arm_present"
        if self.value_loss_excluded_dataset_prefixes or self._prompt_variants_path() is not None:
            mapping["dataset_id"] = "dataset_id"
        if self.mask_value_loss_on_truncation:
            mapping["value_target_valid"] = "value_target_valid"
        if self.flora_step_goals_dir is not None:
            mapping["goal_relabelled"] = "goal_relabelled"
        if include_latent_prompts:
            mapping["latent_prompts"] = "latent_prompts"
            mapping[_text_embedding_lookup.VERBATIM_PROMPTS_KEY] = _text_embedding_lookup.VERBATIM_PROMPTS_KEY
        if include_state_history:
            if state_history_pad_key is None:
                raise ValueError("include_state_history needs state_history_pad_key: a state history has a pad mask.")
            mapping["state_history"] = "observation/state_history"
            mapping[state_history_pad_key] = f"observation/{state_history_pad_key}"
        if include_chunk_delta_reference:
            mapping["chunk_delta_reference"] = "observation/chunk_delta_reference"
        return mapping

    @override
    def create(
        self,
        assets_dirs: pathlib.Path,
        model_config: _model_data_spec.ModelDataSpec,
        *,
        load_norm_stats: bool = True,
    ) -> DataConfig:
        """Build the joint LeRobot RL DataConfig by mixing sub-factory datasets under one shared transform pipeline and norm stats; see DataConfigFactory.create."""
        prompt_variants_path = self._prompt_variants_path()
        num_latent_text_slots = model_config.num_latent_text_slots
        latent_prompt_frame_offsets = (
            None if num_latent_text_slots is None else model_config.latent_prompt_frame_offsets
        )
        state_history = model_config.expert_history.state
        include_state_history = state_history is not None
        state_history_row_order = "most_recent_first" if state_history is None else state_history.layout.row_order
        state_history_pad_key = model_config.expert_state_history_pad_key if include_state_history else None
        if num_latent_text_slots is None and (
            self.argus_step_tables_dir is not None
            or self.flora_step_tables_dir is not None
            or self.now_next_prompts
            or self.online_text_encoder is not None
        ):
            raise ValueError(
                "argus_step_tables_dir, flora_step_tables_dir, now_next_prompts and online_text_encoder need "
                "per-latent prompts."
            )
        if self.online_text_encoder is not None and self.online_text_encoder.max_tokens != model_config.text_seq_len:
            raise ValueError(
                f"The online text encoder packs {self.online_text_encoder.max_tokens} tokens, but the model reads "
                f"{model_config.text_seq_len}."
            )
        # Build each sub's DataConfig via its native factory. Norm stats are
        # skipped on the subs (load_norm_stats=False) because only the joint
        # norm stats matter — they're loaded from `self.assets.assets_dir`
        # at this level.
        sub_data_configs: list[DataConfig] = []
        sub_weights: list[float] = []
        text_embedding_dirs: list[str] = []
        dataset_ids_with_variants: set[str] = set()
        dataset_ids_without_variants: set[str] = set()
        resolved_specs = (
            None if self.resolved_datasets_path is None else read_resolved_datasets(self, self.resolved_datasets_path)
        )
        for sub_index, sub_spec in enumerate(self.sub_datasets):
            factory = sub_spec.factory
            if resolved_specs is not None:
                # Factories take either explicit specs or a root to discover them under, so both change at once.
                explicit_specs: dict[str, Any] = {"datasets": resolved_specs[sub_index]}
                if hasattr(factory, "discover_root"):
                    explicit_specs["discover_root"] = None
                factory = dataclasses.replace(factory, **explicit_specs)
            # CLI overrides that target nested sub-factory fields. Applied via
            # `dataclasses.replace` so the original factory tuple stays immutable.
            # Empty tuple == use sub-factory default (typically `VAL_ONLY_REPOS`).
            if self.robocoin_val_only_repos and isinstance(factory, RoboCoinLeRobotDataConfig):
                factory = dataclasses.replace(factory, val_only_repos=frozenset(self.robocoin_val_only_repos))
            if self.agibot_val_only_task_ids and isinstance(factory, AgiBotWorldLeRobotDataConfig):
                factory = dataclasses.replace(factory, val_only_task_ids=frozenset(self.agibot_val_only_task_ids))
            # Propagate the joint-level RL scalars onto each sub-factory so the
            # configured discount / reward apply uniformly. `factory.create()`
            # below reads these off the sub-factory, not this joint config, so
            # without this the sub-factory defaults silently win (e.g. mc_return
            # discounted at the sub default 0.99 instead of the joint value).
            # Only RL sub-factories carry these fields (BC subs like AgiBot-Beta
            # do not), so apply selectively.
            sub_factory_fields = {f.name for f in dataclasses.fields(factory)}
            rl_scalar_overrides = {
                name: getattr(self, name)
                for name in ("discount", "reward_scale", "reward_bias")
                if name in sub_factory_fields
            }
            if rl_scalar_overrides:
                factory = dataclasses.replace(factory, **rl_scalar_overrides)
            # Let factories with instruction filters apply them when building their data configs.
            if "skip_subtask_instructions" in sub_factory_fields:
                factory = dataclasses.replace(factory, skip_subtask_instructions=self.skip_subtask_instructions)
            if "keep_subtask_instructions" in sub_factory_fields:
                factory = dataclasses.replace(factory, keep_subtask_instructions=self.keep_subtask_instructions)
            # Propagate the prediction-video drop so each sub skips decoding the
            # future-frame target (value-only validation reads only observation_video).
            if "drop_prediction_video_views" in sub_factory_fields:
                factory = dataclasses.replace(factory, drop_prediction_video_views=self.drop_prediction_video_views)
            sub_dc = factory.create(assets_dirs, model_config, load_norm_stats=False)
            # Joint composition controls override the values produced by sub-factories.
            if "skip_subtask_instructions" not in sub_factory_fields:
                sub_dc = dataclasses.replace(sub_dc, skip_subtask_instructions=self.skip_subtask_instructions)
            if "keep_subtask_instructions" not in sub_factory_fields:
                sub_dc = dataclasses.replace(sub_dc, keep_subtask_instructions=self.keep_subtask_instructions)
            # An absent arm records nothing to command; the loader fills its groups with a placeholder.
            absent_arm_groups = {
                group.name for arm in factory.absent_arms() for group in self.action_space_spec.arm_groups(arm)
            }
            sub_dc = dataclasses.replace(
                sub_dc,
                start_stride=self.start_stride if sub_spec.start_stride is None else sub_spec.start_stride,
                max_episode_length_seconds=self.max_episode_length_seconds,
                achieved_actions=self.achieved_actions,
                commanded_action_groups=tuple(
                    group for group in self.commanded_action_groups if group not in absent_arm_groups
                ),
                unscored_action_groups=sub_spec.unscored_action_groups,
                absent_arms=factory.absent_arms(),
                emits_arm_present=self._has_absent_arms(),
                action_history_steps=self.action_history_steps,
                video_conditioning_action_horizon=self.video_conditioning_action_horizon,
                policy_input_image_views=select_policy_input_image_views(
                    sub_dc.image_views,
                    self.policy_input_image_view_keys,
                ),
                camera_crop=self.camera_crop,
                target_image_size=None if self.camera_crop is not None else sub_dc.target_image_size,
                latent_prompt_frame_offsets=latent_prompt_frame_offsets,
                state_history_lag_seconds=() if state_history is None else state_history.lag_seconds,
                state_history_lag_rounding=self.state_history_lag_rounding,
                state_history_row_order=state_history_row_order,
            )
            sub_dc = self.with_step_prompting(sub_dc)
            if self.commanded_action_delays == "measured":
                assert sub_dc.lerobot_datasets is not None
                sub_commands_grippers = sub_dc.achieved_actions and bool(sub_dc.commanded_action_groups)
                delay_seconds = [
                    factory.commanded_action_delay_seconds(dataset) if sub_commands_grippers else 0.0
                    for dataset in sub_dc.lerobot_datasets
                ]
                sub_dc = dataclasses.replace(
                    sub_dc,
                    lerobot_datasets=tuple(
                        dataclasses.replace(dataset, commanded_action_delay_s=delay)
                        for dataset, delay in zip(sub_dc.lerobot_datasets, delay_seconds, strict=True)
                    ),
                )
            if self.mask_value_loss_on_truncation:
                assert sub_dc.lerobot_datasets is not None
                sub_dc = dataclasses.replace(
                    sub_dc,
                    lerobot_datasets=tuple(
                        dataclasses.replace(dataset, mask_value_loss_on_truncation=True)
                        for dataset in sub_dc.lerobot_datasets
                    ),
                )
            sub_data_configs.append(sub_dc)
            sub_weights.append(float(sub_spec.weight))
            if prompt_variants_path is not None:
                assert sub_dc.lerobot_datasets is not None
                sub_dataset_ids = {dataset.name for dataset in sub_dc.lerobot_datasets}
                if sub_spec.prompt_variants_path is None:
                    dataset_ids_without_variants |= sub_dataset_ids
                else:
                    variant_free_ids = {
                        dataset_id
                        for dataset_id in sub_dataset_ids
                        if dataset_id.startswith(sub_spec.prompt_variant_free_dataset_prefixes)
                    }
                    for prefix in sub_spec.prompt_variant_free_dataset_prefixes:
                        if not any(dataset_id.startswith(prefix) for dataset_id in sub_dataset_ids):
                            raise ValueError(
                                f"{type(sub_spec.factory).__name__}'s prompt_variant_free_dataset_prefixes entry "
                                f"{prefix!r} names none of its datasets."
                            )
                    dataset_ids_without_variants |= variant_free_ids
                    dataset_ids_with_variants |= sub_dataset_ids - variant_free_ids
            # `text_embeddings_dir` is not on the base `DataConfigFactory`; only some
            # sub-factory types declare it, so probe for it rather than access strictly.
            sub_text_dir = getattr(factory, "text_embeddings_dir", None)
            if sub_text_dir is not None:
                text_embedding_dirs.append(sub_text_dir)

        # Every sub feeds one shared repack, so a mixed-mode mix would map keys only some subs emit.
        sub_rl_modes = {sub_dc.rl_mode for sub_dc in sub_data_configs}
        if len(sub_rl_modes) > 1:
            raise ValueError(
                f"Joint config {self.repo_id!r} mixes rl_mode and non-rl_mode sub-datasets; "
                "all subs must agree so the shared repack maps the same keys for every sample."
            )
        sub_rl_mode = sub_rl_modes.pop() if sub_rl_modes else True
        if self.chunk_delta_reference:
            if not self.use_chunk_wise_delta:
                raise ValueError(
                    "chunk_delta_reference is the reference of chunk-wise deltas; set use_chunk_wise_delta."
                )
            if sub_rl_mode:
                raise ValueError("chunk_delta_reference has no successor reference, so its subs cannot use rl_mode.")
            if lacking := [sub_dc.repo_id for sub_dc in sub_data_configs if not sub_dc.molmo_yam_joint_space_actions]:
                raise ValueError(
                    f"chunk_delta_reference needs every sub to emit one (YAM joint_space_actions); {lacking} do not."
                )
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    self._base_repack_mapping(
                        sub_rl_mode=sub_rl_mode,
                        include_latent_prompts=num_latent_text_slots is not None,
                        include_state_history=include_state_history,
                        state_history_pad_key=state_history_pad_key,
                        include_chunk_delta_reference=self.chunk_delta_reference,
                    )
                )
            ]
        )

        data_transform_inputs: list[_transforms.DataTransformFn] = []
        if (
            model_config.expert_relative_gripper_pose_conditioning
            or model_config.expert_projected_gravity_conditioning
            or include_state_history
        ):
            data_transform_inputs.append(
                _transforms.RequireFinite(("state", "state_history") if include_state_history else ("state",))
            )
        if self.online_text_encoder is not None and text_embedding_dirs:
            raise ValueError("Sub-datasets with text_embeddings_dir cannot mix with an online text encoder.")
        if prompt_variants_path is not None:
            if not text_embedding_dirs and self.online_text_encoder is None:
                raise ValueError(
                    "Prompt variants require sub-datasets with text_embeddings_dir or an online text encoder."
                )
            if overlap := dataset_ids_with_variants & dataset_ids_without_variants:
                raise ValueError(
                    f"Datasets {sorted(overlap)[:5]} appear in subs with and without prompt variants, so their "
                    "samples cannot be told apart by dataset_id."
                )
            # Runs before the value-loss mask, which consumes `dataset_id` when it has prefixes to match.
            data_transform_inputs.append(
                _text_embedding_lookup.PromptVariantSampler(
                    prompt_variants_path,
                    frozenset(dataset_ids_with_variants),
                    self.prompt_variant_mode,
                    drop_dataset_id=not self.value_loss_excluded_dataset_prefixes,
                )
            )
        if self.value_loss_excluded_dataset_prefixes or self.mask_value_loss_on_truncation:
            data_transform_inputs.append(
                _transforms.ValueLossMaskByDatasetPrefix(self.value_loss_excluded_dataset_prefixes)
            )
        if self.use_chunk_wise_delta:
            data_transform_inputs.append(_transforms.ChunkWiseDeltaActions(**self._chunk_delta_spaces()))
        if text_embedding_dirs:
            data_transform_inputs.extend(
                shared.prompt_text_embedding_inputs(
                    # Subs sharing one store (e.g. the prompt-variant store) would otherwise load it once each.
                    tuple(dict.fromkeys(text_embedding_dirs)),
                    self.text_embedding_manifest,
                    num_latent_text_slots=num_latent_text_slots,
                )
            )
        if self.online_text_encoder is not None:
            assert num_latent_text_slots is not None
            data_transform_inputs.append(
                _ltx_prompt_tokens.TokenizeLatentPrompts(
                    _ltx_prompt_tokens.prompt_tokenizer(self.online_text_encoder), num_latent_text_slots
                )
            )

        data_transform_outputs: list[_transforms.DataTransformFn] = []
        if self.use_chunk_wise_delta:
            data_transform_outputs.append(_transforms.InverseChunkWiseDeltaActions(**self._chunk_delta_spaces()))
        data_transforms = _transforms.Group(inputs=data_transform_inputs, outputs=data_transform_outputs)

        model_transform_inputs: list[_transforms.DataTransformFn] = []
        if self._has_absent_arms():
            # A model transform, so it runs after Normalize and Clip and its zeros are normalized values.
            model_transform_inputs.append(
                _transforms.ZeroAbsentArms(action_space=self.action_space_spec, state_space=self.state_space_spec)
            )
        if not self.image_views:
            model_transform_inputs.append(_transforms.ResizeImages(self.image_size, self.image_size))
        video_input_dtype = model_config.raw_video_input_dtype
        if video_input_dtype is not None:
            if video_input_dtype not in ("float32", "bfloat16"):
                raise ValueError(
                    f"Raw video inputs require a float32 or bfloat16 VAE activation dtype, got {video_input_dtype!r}."
                )
            model_transform_inputs.append(_transforms.CastRawVideoInputs(video_input_dtype))
        model_transforms = _transforms.Group(inputs=model_transform_inputs)

        asset_id = self.resolve_asset_id()
        norm_stats = self.load_norm_stats_or_none(
            assets_dirs, asset_id, load_norm_stats=load_norm_stats, use_chunk_wise_delta=self.use_chunk_wise_delta
        )
        use_quantile_norm = self.normalization_scheme == "quantile"
        if use_quantile_norm:
            validate_quantile_scheme(
                clip_normalized_bounds=self.clip_normalized_bounds,
                norm_stats=norm_stats,
                skip_norm_mask=self.skip_norm_mask,
                action_history_steps=self.action_history_steps,
            )

        image_views = resolve_image_view_offsets(self.image_views, model_config)
        return DataConfig(
            repo_id=self.repo_id,
            asset_id=asset_id,
            norm_stats=norm_stats,
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            use_quantile_norm=use_quantile_norm,
            quantile_scale_floor=ACTION_QUANTILE_SCALE_FLOOR if use_quantile_norm else None,
            rl_mode=True,
            discount=self.discount,
            reward_scale=self.reward_scale,
            reward_bias=self.reward_bias,
            lerobot_dataset_class="joint",
            lerobot_sub_data_configs=tuple(sub_data_configs),
            lerobot_sub_weights=tuple(sub_weights),
            lerobot_sub_max_episodes_for_norm_stats=self.sub_max_episodes_for_norm_stats,
            clip_normalized_bounds=self.clip_normalized_bounds,
            skip_norm_mask=self.skip_norm_mask,
            # Keep the full joint loader contract. Store-served raw views are excluded
            # by the repack and skipped by each sub-dataset's latent reader.
            image_views=image_views,
            camera_crop=self.camera_crop,
            policy_input_image_views=select_policy_input_image_views(
                image_views,
                self.policy_input_image_view_keys,
            ),
            use_chunk_wise_delta=self.use_chunk_wise_delta,
            chunk_delta_reference=self.chunk_delta_reference,
            action_space_spec=self.action_space_spec,
            state_space_spec=self.state_space_spec,
            target_image_size=(self.image_size, self.image_size),
            video_conditioning_action_horizon=self.video_conditioning_action_horizon,
            achieved_actions=self.achieved_actions,
            commanded_action_groups=self.commanded_action_groups,
            action_history_steps=self.action_history_steps,
        )
