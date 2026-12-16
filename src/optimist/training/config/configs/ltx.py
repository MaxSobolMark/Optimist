"""LTX-2.5 release recipes for joint video, action and value learning.

A single frame grid defines the 1.5 s history and 3 s future. The video, IQL and
own-motion trainers share the data sources and training infrastructure.
Optimist-Base uses the EMA video teacher. Optimist uses its distilled PDD student.
"""

import dataclasses
import importlib
import os
import types
from typing import Any

from flax import nnx

from optimist.policies import yam_policy as _yam_policy
from optimist.shared import nnx_utils as _nnx_utils
from optimist.training.config.configs import maxdiffusion_mot_config_available
from optimist.training.config.configs.serving import NOW_NEXT_FLORA_V2_PROMPT_STYLE
from optimist.training.config.configs.serving import latent_prompt_style_metadata
from optimist.training.config.configs.serving import serve_policy_metadata
from optimist.training.config.configs.serving import video_sampler_metadata
from optimist.training.config.delta import override
from optimist.training.config.train_config import TrainConfig
import optimist.training.optimizer as _optimizer
import optimist.training.weight_loaders as weight_loaders
import optimist.value_functions.heads as _heads
import optimist.value_functions.networks.precomputed as _precomputed_network
import optimist.value_functions.value_function as _value_function
from optimist.video_prediction import latent_descriptors as _descriptors
import optimist.video_prediction.backbones.ltx as _ltx
import optimist.video_prediction.joint.config as _joint_config
import optimist.video_prediction.joint.pdd as _pdd
from optimist_core import yam_inputs as _yam_inputs
import optimist_core.image_view_config as image_view_config
from optimist_core.ltx_prompt_tokens import LtxTextEncoderConfig
import optimist_core.unified_state_action_spaces as _state_action_spaces
from optimist_data.agibot_beta_lerobot_dataset import AgiBotBetaCameraMotionFilter
from optimist_data.agibot_world_lerobot_dataset import CameraMotionFilter
from optimist_data.data_config import ACTION_QUANTILE_CLIP_BOUND
from optimist_data.data_config import AssetsConfig
from optimist_data.data_config import DataConfigFactory
from optimist_data.data_configs.abc import ABC_RIG_TABLE_VALUE_STATUSES
from optimist_data.data_configs.abc import AbcLeRobotDataConfig
from optimist_data.data_configs.agibot import AgiBotBetaLeRobotDataConfig
from optimist_data.data_configs.agibot import AgiBotWorldLeRobotDataConfig
import optimist_data.data_configs.droid_single as _droid_single
from optimist_data.data_configs.droid_single import DroidSingleArmLeRobotDataConfig
from optimist_data.data_configs.fineart import FineArtLeRobotDataConfig
import optimist_data.data_configs.hifi_umi as _hifi_umi
import optimist_data.data_configs.human_1m as _human_1m
import optimist_data.data_configs.hy_embodied as _hy_embodied
from optimist_data.data_configs.hy_embodied import HyEmbodiedLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotDataConfig
from optimist_data.data_configs.joint import JointLeRobotSubSpec
from optimist_data.data_configs.lerobot_base import SKIP_SUBTASK_INSTRUCTIONS
from optimist_data.data_configs.molmo_yam import MolmoYamLeRobotDataConfig
from optimist_data.data_configs.molmo_yam import YamMotInferenceDataConfig
import optimist_data.data_configs.openneodata_single as _openneodata_single
from optimist_data.data_configs.openneodata_single import OpenNeoDataSingleArmLeRobotDataConfig
import optimist_data.data_configs.openneodata_umi as _openneodata_umi
from optimist_data.data_configs.openneodata_umi import OpenNeoDataUmiLeRobotDataConfig
from optimist_data.data_configs.realsource import RealSourceLeRobotDataConfig
from optimist_data.data_configs.robocoin import AGILEX_COBOT_MAGIC_DATASET_PREFIXES
from optimist_data.data_configs.robocoin import RoboCoinLeRobotDataConfig
from optimist_data.data_configs.robomind2 import RoboMind2LeRobotDataConfig
from optimist_data.data_configs.worldengine import WorldEngineLeRobotDataConfig
from optimist_data.latent_queue import LatentQueueConfig
from optimist_data.lerobot_rl_dataset import StaticClipFilter
from optimist_data.rolling_fragments.mix import RollingFragmentDatasetBalance
from optimist_data.rolling_fragments.mix import RollingFragmentUpsampling

# LTX's causal VAE encodes a clip's first frame alone and every later group of eight frames into one latent.
_FRAMES_PER_LATENT = 8
# Each video latent token covers a 32x32 pixel patch: the VAE's 32x spatial compression at the transformer's patch
# size of 1.
_LATENT_TOKEN_PIXELS = 32


@dataclasses.dataclass(frozen=True)
class _FrameLayout:
    """One causal encode on a uniform frame grid, frame 0 being the current frame.

    The history is a single-frame latent followed by eight-frame latents ending at the current frame
    (`num_history_latents` latents in all); the prediction is `num_prediction_latents` eight-frame latents.
    """

    frame_step_seconds: float
    num_history_latents: int
    num_prediction_latents: int

    def _frames(self, *frame_indices: int) -> tuple[float, ...]:
        return tuple(index * self.frame_step_seconds for index in frame_indices)

    def _eight_frame_chunks(self, first_frame: int, num_latents: int) -> tuple[tuple[float, ...], ...]:
        """The frame offsets of `num_latents` consecutive eight-frame latents, the first starting at `first_frame`."""
        return tuple(
            self._frames(*range(start, start + _FRAMES_PER_LATENT))
            for start in range(first_frame, first_frame + num_latents * _FRAMES_PER_LATENT, _FRAMES_PER_LATENT)
        )

    @property
    def _first_history_frame(self) -> int:
        return -(self.num_history_latents - 1) * _FRAMES_PER_LATENT

    @property
    def _history_chunks(self) -> tuple[tuple[float, ...], ...]:
        first = self._first_history_frame
        return (self._frames(first), *self._eight_frame_chunks(first + 1, self.num_history_latents - 1))

    @property
    def obs_latent_descriptors(self) -> tuple[_descriptors.VaeEncodeDescriptor, ...]:
        return (
            _descriptors.VaeEncodeDescriptor(
                chunks=self._history_chunks, emitted_slots=tuple(range(self.num_history_latents))
            ),
        )

    @property
    def pred_latent_descriptors(self) -> tuple[_descriptors.VaeEncodeDescriptor, ...]:
        num_latents = self.num_history_latents + self.num_prediction_latents
        return (
            _descriptors.VaeEncodeDescriptor(
                chunks=(*self._history_chunks, *self._eight_frame_chunks(1, self.num_prediction_latents)),
                emitted_slots=tuple(range(self.num_history_latents, num_latents)),
            ),
        )

    @property
    def obs_view_offsets(self) -> tuple[float, ...]:
        return self._frames(*range(self._first_history_frame, 1))

    @property
    def prediction_video_offsets(self) -> tuple[float, ...]:
        return self._frames(*range(1, self.num_prediction_latents * _FRAMES_PER_LATENT + 1))

    def num_video_latent_tokens(self, pixel_height: int, pixel_width: int) -> int:
        tokens_per_latent = (pixel_height // _LATENT_TOKEN_PIXELS) * (pixel_width // _LATENT_TOKEN_PIXELS)
        return (self.num_history_latents + self.num_prediction_latents) * tokens_per_latent


# 1.5 s of history and a 3 s prediction on the 32/3 Hz grid (frame k at k * 3 / 32 s, exact in binary).
_LAYOUT = _FrameLayout(frame_step_seconds=3 / 32, num_history_latents=3, num_prediction_latents=4)
# Three camera tiles of 192x256 side by side.
_PIXEL_HEIGHT = 192
_PIXEL_WIDTH = 768

# Replace storage placeholders before use. See docs/release/assets.md and data_pipeline/README.md.
_EUROPE = "gs://YOUR-EU-DATA"


def _row_views(camera_layout: tuple[str, str, str]) -> tuple[image_view_config.ImageViewConfig, ...]:
    """Tile the three cameras on the same frame grid as the model."""
    return tuple(
        image_view_config.ImageViewConfig(
            output_key=output_key,
            camera_layout=camera_layout,
            composite_height=_PIXEL_HEIGHT,
            composite_width=_PIXEL_WIDTH,
            offsets=offsets,
            normalize_to="minus_one_one",
            tile_layout="row",
        )
        for output_key, offsets in (
            ("observation_video", _LAYOUT.obs_view_offsets),
            ("prediction_video", _LAYOUT.prediction_video_offsets),
        )
    )


# =============================================================================
# Shared prompt and camera filters
# =============================================================================

# Every wording AgiBot World's annotations use for its cinema ticket subtasks (checking and handing over tickets).
_AGIBOT_WORLD_CINEMA_TICKET_INSTRUCTIONS = (
    "The right arm takes the ticket from the customer and checks it.",
    "The right arm takes the ticket from the customer's hand and checks it.",
    "The right arm takes the movie ticket from the customer and verifies it.",
    "The right arm takes the ticket from the customer and verifies it.",
    "Take the ticket from the customer's hand and check it with the right arm.",
    "The right arm hands the ticket to the customer.",
    "The right arm passes the ticket to the customer.",
    "The right arm hands the movie ticket to the customer.",
)
_VIDEO_SKIP_SUBTASK_INSTRUCTIONS = (*SKIP_SUBTASK_INSTRUCTIONS, "", *_AGIBOT_WORLD_CINEMA_TICKET_INSTRUCTIONS)

# Clips whose 1.5 s history or 3 s prediction overlaps camera motion (a moving head camera or base) are dropped.
_CAMERA_MOTION_WINDOW_SECONDS = 3.0
_CAMERA_MOTION_HISTORY_SECONDS = 1.5


def _head_camera_crop(
    head_scale_range: tuple[float, float], *, geometry: image_view_config.CropGeometry
) -> image_view_config.CameraCropConfig:
    """The crop that keeps `head_scale_range` of the head camera's frame and 95% of each wrist camera's.

    Runs trained before tile-aspect windows keep `geometry="frame_aspect"`, so their data, latent bundles and the
    serving that must reproduce their crop stay as they were; new runs take `geometry="tile_aspect"`.
    """
    return image_view_config.CameraCropConfig(
        scale_ranges=(head_scale_range, (0.95, 0.95), (0.95, 0.95)), geometry=geometry
    )


def _joint_data(subs: tuple[JointLeRobotSubSpec, ...], **fields) -> JointLeRobotDataConfig:
    """The joint mix of `subs` as row composites, with `fields` set on top.

    Chunk deltas are taken against achieved (next-state) poses, and the head camera keeps 65-95% of its frame (unless
    `fields` sets `camera_crop`); the wrist cameras keep 95%, biased toward the gripper.
    """
    return JointLeRobotDataConfig(
        **{
            "assets": AssetsConfig(asset_id="joint"),
            "sub_datasets": subs,
            "discount": 0.998,
            "use_chunk_wise_delta": True,
            "image_views": _row_views(("cam_0", "cam_1", "cam_2")),
            "policy_input_image_view_keys": ("observation_video",),
            "camera_crop": _head_camera_crop((0.65, 0.95), geometry="tile_aspect"),
            "achieved_actions": True,
            **fields,
        }
    )


# =============================================================================
# Shared model and trainer pieces
# =============================================================================


def _ltx_backbone(bucket: str) -> _ltx.LtxBackboneSpec:
    """LTX-2.5 at this layout, with the 128-position text context every prompt of the store fits in."""
    assets = f"{bucket}/ltx25_backbone"
    return _ltx.LtxBackboneSpec(
        backbone_kwargs_path=f"{assets}/metadata.json",
        vae_params_path=f"{assets}/vae_params",
        # The backbone pads the features to the text connector's 128-position context, whose padding the connector
        # fills with its registers.
        text_seq_len=128,
        text_context_length=128,
        vae_include_decoder=False,
        attention="splash",
        recompute_blocks_in_backward=True,
        train_shift=_ltx.ltx_resolution_shift(_LAYOUT.num_video_latent_tokens(_PIXEL_HEIGHT, _PIXEL_WIDTH)),
    )


def _frame_layout_fields(layout: _FrameLayout) -> dict[str, Any]:
    """The `JointVideoModelConfig` fields placing the history and prediction latents on `layout`'s frames."""
    return {
        "obs_num_frames": len(layout.obs_view_offsets),
        "pred_num_frames": len(layout.prediction_video_offsets),
        "obs_latent_descriptors": layout.obs_latent_descriptors,
        "pred_latent_descriptors": layout.pred_latent_descriptors,
        "prediction_video_offsets": layout.prediction_video_offsets,
    }


# The fields every LTX video model shares: the layout, video gripper conditioning, and latents produced outside the
# trainer (so the trainer carries no VAE).
_LTX_MODEL_FIELDS = {
    "action_dim": 20,
    "video_gripper_conditioning": True,
    "video_gripper_conditioning_mode": "cross_attention",
    "pixel_height": _PIXEL_HEIGHT,
    "pixel_width": _PIXEL_WIDTH,
    **_frame_layout_fields(_LAYOUT),
    "num_cameras": 3,
    "video_augmentation": "dreamzero_color",
    "external_video_latents": True,
    "include_vae": False,
    "mask_padded_actions": True,
}


def rolling_fragment_plan(plan_dir: str, catalog_id: str, plan_id: str) -> dict[str, str]:
    """The `TrainConfig` fields locating epoch 0 of a rolling-fragment plan."""
    return {
        "rolling_fragment_catalog_path": f"{plan_dir}/catalog-{catalog_id}.json",
        "rolling_fragment_epoch_plan_path": f"{plan_dir}/epoch-0-{plan_id}.json",
        "rolling_fragment_host_runtime_directory": f"{plan_dir}/host-runtime-{plan_id}",
    }


def _serve_history_fields(experts: TrainConfig) -> dict[str, Any]:
    """Use the trainer's commanded action groups when the request carries action history."""
    experts_model: Any = experts.model
    experts_data: Any = experts.data
    action = experts_model.expert_history.action
    fields: dict[str, Any] = {"action_history_steps": 0 if action is None else action.steps}
    if action is not None:
        fields["commanded_action_groups"] = experts_data.commanded_action_groups
    return fields


def _yam_request_metadata(model: Any, serve_data: YamMotInferenceDataConfig) -> dict[str, Any]:
    """The request protocol a YAM server of `model` publishes: the state it reads and the history it checks.

    Every server publishes `state_inputs` (requests carry 16D bimanual gripper poses that the client computes under
    its own rig's calibration, see `yam_policy.BIMANUAL_EEF_POSE_DIM`) and the `expert_history_contract` its
    `ValidateHistoryRequest` enforces. A server of a by-lag state history also publishes the
    `expert_state_history_contract` for older clients. Chronological layouts publish only the shared history contract.
    """
    metadata: dict[str, Any] = {
        _yam_policy.STATE_INPUTS_METADATA_KEY: list(_yam_policy.MOT_REQUEST_STATE_INPUTS),
        "expert_history_contract": _yam_inputs.expert_history_serving_contract(
            model, commanded_action_groups=serve_data.commanded_action_groups
        ),
    }
    state = model.expert_history.state
    if state is not None and state.layout.is_legacy:
        metadata["expert_state_history_contract"] = model.expert_state_history_contract
    return metadata


# Norm stats over each dataset's first 50 episodes (ABC: 400). The raw-episode stats stream applies no transition
# keep masks, and building the AgiBot World and Beta camera-motion filters reads every episode's action parquet; the
# stream takes each repo's episodes in order, so a prefix changes no statistic while sparing those reads. ABC keeps a
# positional prefix before its ee_pose subset is taken, and its first episode with a logged ee_pose is at position
# 239, so it needs the longer prefix.
_NORM_STATS_EPISODES_PER_DATASET = 50
_ABC_NORM_STATS_EPISODE_PREFIX = 400


_ARGUS_BUCKET = "gs://YOUR-EU-LABELS"
_VIDEO_NORM_STATS = f"{_EUROPE}/norm_stats/wan_5_datasets_mc_video_3s_4latents_history"
_ACTION_HORIZON = 90
_EXPERT_HIDDEN_DIM = 1024
# Freezes everything but the MoT experts and their Polyak targets, which `EMA_TARGET_PARAM_FILTER` keeps out of training
# and in fp32: the VAE, the video backbone and the PDD heads a model beside it carries (`pdd_heads` holds distilled
# weights that the experts' loss never reads). Parameters only: the trainer casts frozen state to bfloat16, which the
# VAE's RNG keys cannot take.
MOT_EXPERTS_ONLY_FREEZE_FILTER = nnx.All(
    nnx.Param, _nnx_utils.PathRegex(r".*(?:vae|pdd_heads|backbone/(?!mot_(?:target_)?experts(?:/|$))).*")
)
_LTX_NUM_BLOCKS = 48
_UMI_PROPRIO_PROJECT_NAME = "wan_value_action"
_EU_MODELS = "gs://YOUR-EU-MODELS"
_UMI_PROPRIO_HISTORY_LAG_SECONDS = tuple(lag / 10 for lag in range(1, 16))
_UMI_PROPRIO_ENCODER_HIDDEN_DIM = 1024
_PRODUCER_NUM_WORKERS = 14
_UMI_PROPRIO_STATS_FILENAME = "expert_proprio_stats.json"
_MERGED_SERVE_ROOT = "/mnt/YOUR-SERVING-ROOT/ltx_yam_serve"
_YAM_SERVE_CHECKPOINT_SEED = 42
_US_MODELS = "gs://YOUR-US-MODELS"
_YAM_SERVE_BACKBONE_ASSETS = f"{_US_MODELS}/ltx25_backbone"
_YAM_SERVE_GUIDANCE_SCALE = 3.0
_YAM_SERVE_GUIDANCE_RESCALE = 0.7
_YAM_SERVE_DATA_PARALLELISM = 2
_YAM_SERVE_MODEL_FIELDS: dict[str, Any] = {
    "external_video_latents": False,
    "external_successor_observation_latents": False,
    "include_vae": True,
    "backbone_feature_depth": None,
    "classifier_free_guidance_scale": _YAM_SERVE_GUIDANCE_SCALE,
    "classifier_free_guidance_rescale": _YAM_SERVE_GUIDANCE_RESCALE,
    "ici_data_parallelism": _YAM_SERVE_DATA_PARALLELISM,
    "ici_context_parallelism": 1,
    "ici_tensor_parallelism": -1,
}
_YAM_SERVE_BACKBONE_FIELDS: dict[str, Any] = {"attention": "dot_product", "vae_include_decoder": True}
_YAM_ACTION_FPS = 30.0
# Keep the published five-slot action policy contract and the matching statistics recipes.
# Now/next training packs just the one prompt that every latent and the expert read.
_FIVE_SLOT_PROMPTS = {
    "num_latent_text_slots": 5,
    "latent_text_group_size": 4,
    "latent_text_observation_capacity": None,
    "latent_text_video_capacity": 16,
    "latent_text_connector_capacity": 20,
    "latent_text_prompts_per_sample": None,
    "latent_text_history_prompts": False,
}
_LATENT_TEXT_FIELDS = tuple(_FIVE_SLOT_PROMPTS)
_FIVE_SLOT_MODEL_FIELDS = {f"model.{field}": value for field, value in _FIVE_SLOT_PROMPTS.items()}
GPU_SERVE_ROOT = "checkpoints/ltx_serve"
_ARM_PREFIX_STEP_TABLES = frozenset({"agibot_beta", "agibot_world", "molmo_yam", "abc", "robomind2"})
_FLORA_V2_TABLES = frozenset(
    {
        "droid",
        "openneodata_single",
        "abc",
        "agibot_beta",
        "agibot_world",
        "molmo_yam",
        "robomind2",
        "robocoin",
        "worldengine",
        "fineart",
        "realsource",
        "hifi_umi",
        "human_1m",
        "hy_embodied",
        "openneodata_umi",
    }
)
_FLORA_PROBABILITY_WITH_ARGUS = 0.8
_ABC_EPISODE_TIMING = f"{_EUROPE}/abc_130k_episode_timing/episode_timing.jsonl"
# ABC episodes whose wrist videos still miss their rows by more than 100 ms after the 2026-11-19 camera-sync rebuild,
# and those deleted from the source dataset since its conversion (so unverifiable).
_ABC_EPISODE_EXCLUSIONS = f"{_EUROPE}/abc_130k_episode_exclusions/camera_sync.json"
_ARGUS_CLOCKFIX_STEP_TABLES = f"{_EUROPE}/step_tables/argus_v1_flora_v1_arms_clockfix_v1"
_ARGUS_TABLES = frozenset({"agibot_beta", "agibot_world", "molmo_yam", "abc", "robomind2"})
LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME = "optimist_base_video"
LTX25_DISTILL_NAME = "optimist_distill"
_MISTAKE_WINDOWS_DIR = f"{_EUROPE}/failure_mining/windows"
# Every window covers the starts of all clips that touch a failure: from 3 s before it to 1.5 s after it.
_MISTAKE_WINDOWS = (
    # ABC's human mistake spans that Opus confirmed, at the frames Opus placed the failure.
    f"{_MISTAKE_WINDOWS_DIR}/mistake_windows_abc.json",
    # Failed grasps followed by a retry, found in the gripper signals of RealOmin, Hy-Embodied, DROID, TRI LBM,
    # OpenNeoData's single-arm robots, HiFi-UMI and the RoboCOIN AgileX repos; each failure is the failed closure +-1 s.
    f"{_MISTAKE_WINDOWS_DIR}/mistake_windows_failed_retry.json",
    # Mistake windows on WorldEngine, FineART, MolmoYAM, AgiBot World, AgiBot Beta, RoboCOIN and RoboMIND2.
    f"{_MISTAKE_WINDOWS_DIR}/mistake_windows_without_abc.json",
)
_MISTAKE_EXTRA_COPIES = 4
_FLORA_STEP_TABLES = f"{_EUROPE}/step_tables/flora_v2"
_NOW_NEXT_MISTAKES_PLAN_DIR = f"{_EUROPE}/rolling_fragment_plans/{LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME}/europe_h56"
_NOW_NEXT_MISTAKES_CATALOG_ID = "0a250a5b7739c1de2816a20a1dada8231880d32439465321aa51aca2c065b9ec"
_NOW_NEXT_MISTAKES_PLAN_ID = "d6c98a857d3f3a96248ef5855475a2d96940897238739b218e49c3f581689aa9"
_FLORA_STEP_GOALS = f"{_EUROPE}/relabels/flora_groups_v1/step_goals/flora_v2_share20_cap50"
LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME = "optimist_value"
_PDD_STUDENT_PARAMS = f"{_EU_MODELS}/checkpoints/frozen/{LTX25_DISTILL_NAME}/42/249/params"
_IQL_VALUE_EXPERTS_ON_PDD_PLAN_DIR = (
    f"{_EUROPE}/rolling_fragment_plans/{LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME}/europe_h128"
)
_IQL_VALUE_EXPERTS_ON_PDD_CATALOG_ID = "4b1a8924c3eb67317c23689b22b1db652dcf23c8d95cd974232fa7a6e310dafb"
_IQL_VALUE_EXPERTS_ON_PDD_PLAN_ID = "c8e16c2d3e9df1df23fbc48d04e8102fd1b5f01defad0828242de1d391033224"
_UMI_TOKENS_L1_PRODUCER_WORKER_BATCH_SIZE = 8
_R2C_TABLES_DIR = f"{_EU_MODELS}/interarm/r2c"
# The RealSource recording unit whose episodes are left out of the UMI proprio expert's mix, named by the first of its
# three camera serials. The audit could not settle between the robot description's right-arm mount and the one the
# unit's shipped calibration gives (about 5 degrees and 49 mm apart), and the loader's right grasp point sits about 5 cm
# off from the calibration's. The unit's 515 episodes are in Place_the_slippers and Prepare_the_birthday_cake.
_REALSOURCE_EXCLUDED_CAMERA_SERIALS = ("419222302011",)
# AgiBot Beta logs the torso's lift and the arms' end-effector heights with spikes of one to three frames that are no
# movement of the camera or the arms (the audit's lift-glitch episodes: 4,241, and 2,237 of them with a spike in the
# logged end poses too). Beta's start filter therefore takes the lift through a median of 15 frames, which keeps the
# smooth lift movements the camera does follow, so their windows are still dropped, and drops the windows holding an
# end-effector height that departs from its median of 7 frames by more than 0.03 m.
_BETA_LIFT_MEDIAN_FILTER_FRAMES = 15
_BETA_END_HEIGHT_SPIKE_THRESHOLD_METERS = 0.03
_BETA_END_HEIGHT_SPIKE_MEDIAN_FRAMES = 7
_BETA_EXCLUDED_EPISODES_TABLE = f"{_R2C_TABLES_DIR}/agibot_beta_timing_noise_episodes_r2c.parquet"
_ROBOCOIN_EPISODES_TABLE = f"{_R2C_TABLES_DIR}/agilex_r2_robocoin_episodes_r2c.parquet"
# Sub-datasets left out of the UMI proprio expert mix because the arm placement its cross-arm poses read is unknown. An
# entry is the asset id of a sub-dataset, or "<asset id>:<setup>" for one RoboMIND 2.0 setup. Placements the audit
# measured or a robot's published description gives are selected on their factories instead
# (`_for_umi_proprio_action_expert`). RoboMIND 2.0 is left out whole, its AgileX fixed and mobile setups as well as its
# Franka: the calibration of the AgileX setups could not be verified, and for the Franka the audit could not tell the
# loader's 1.0 m spacing from its own 1.03 m (+-0.04 m), its per-episode layouts differing from the loader's by 3 to 6
# cm in 92% of the 1,563 episodes and giving none for the rest. The sub-datasets after it in the wider mix move up one
# position; nothing else addresses them by position except `_compute_norm_stats_twin`, whose positions (0 to 4) all lie
# before it.
_UMI_CROSS_ARM_GEOMETRY_EXCLUSIONS: tuple[str, ...] = ("robomind2",)
LTX25_OWN_MOTION_NOW_NEXT_NAME = "optimist_base_action"
_OWN_MOTION_EXP_NAME = LTX25_OWN_MOTION_NOW_NEXT_NAME
_OWN_MOTION_NUM_TRAIN_STEPS = 100_000
_NOW_NEXT_MISTAKES_VIDEO_MODEL_STEP = 19_999
_FROZEN_NOW_NEXT_MISTAKES_VIDEO_MODEL_PARAMS = (
    f"{_EU_MODELS}/checkpoints/frozen/{LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME}/42/"
    f"{_NOW_NEXT_MISTAKES_VIDEO_MODEL_STEP}/params"
)
# Byte-identical copies of the objects the video recipe reads from `_EUROPE` that decide what this run trains on. The
# originals may be rewritten in place (camera-sync exclusions have already changed at the
# path they have), which would change this run's episodes or prompts under it, and a spot retry discovers its episodes
# again. Each keeps its source's path below `_FROZEN_INPUTS`.
_FROZEN_INPUTS = f"{_EU_MODELS}/frozen_inputs"
_FROZEN_FLORA_STEP_TABLES = f"{_FROZEN_INPUTS}/step_tables/flora_v2"
_FROZEN_ARGUS_STEP_TABLES = f"{_FROZEN_INPUTS}/step_tables/argus_v1_flora_v1_arms_clockfix_v1"
_FROZEN_ABC_EPISODE_TIMING = f"{_FROZEN_INPUTS}/abc_130k_episode_timing/episode_timing.jsonl"
_FROZEN_ABC_EPISODE_EXCLUSIONS = f"{_FROZEN_INPUTS}/abc_130k_episode_exclusions/camera_sync.json"
# The fields through which the now/next video models prompt and frame their samples. The experts read them as the
# video model trained with them: the step tables, how a sample draws its Flora or Argus steps, the "Now: ... Next: ..."
# text, the prompt skip list and online text encoder, and the camera crop.
_NOW_NEXT_VIDEO_DATA_FIELDS = (
    "argus_step_tables_dir",
    "argus_step_tables",
    "argus_step_arm_prefix_tables",
    "argus_step_caption_prompt_tables",
    "flora_step_tables_dir",
    "flora_step_tables",
    "flora_step_probability",
    "now_next_prompts",
    "skip_subtask_instructions",
    "online_text_encoder",
    "camera_crop",
)
_HY_EMBODIED_BALANCE_WEIGHT = 0.5
_OWN_MOTION_PLAN_NAME = "euw4_h192"
_OWN_MOTION_CATALOG_ID = "a67d8f12985051fc43e67e11029d06e3eb7a114d679be366c5f652ab8f961436"
_OWN_MOTION_PLAN_ID = "b71e91938229b1a8512bfda6a6042fe387c77635523aad219c141d8ba67bb1ef"


def _umi_proprio_compute_norm_stats_twin(config: TrainConfig) -> TrainConfig:
    """Compute ordinary normalization statistics before the separate UMI history pass."""

    def for_statistics(sub: JointLeRobotSubSpec) -> JointLeRobotSubSpec:
        factory = sub.factory
        if isinstance(factory, RoboCoinLeRobotDataConfig):
            # Its cache identity depends on discovering the whole tree. Limit only the streamed episodes.
            return sub
        limit = (
            _ABC_NORM_STATS_EPISODE_PREFIX
            if isinstance(factory, AbcLeRobotDataConfig)
            else _NORM_STATS_EPISODES_PER_DATASET
        )
        if isinstance(factory, (AgiBotWorldLeRobotDataConfig, AgiBotBetaLeRobotDataConfig)):
            factory = dataclasses.replace(factory, camera_motion_filter=None)
        return dataclasses.replace(sub, factory=dataclasses.replace(factory, max_num_demos=limit))

    return override(
        config,
        name=f"{config.name}_compute_norm_stats",
        **{
            **_FIVE_SLOT_MODEL_FIELDS,
            "model.expert_history": _joint_config.ExpertHistoryConfig(),
            "data.action_history_steps": 0,
            "data.sub_max_episodes_for_norm_stats": _NORM_STATS_EPISODES_PER_DATASET,
            "data.sub_datasets": tuple(map(for_statistics, config.data.sub_datasets)),
        },
    )


def _v5e_sized_producer(config: TrainConfig) -> TrainConfig:
    """Size the latent producer's workers and caches for a v5e host."""
    return override(
        config,
        name=f"{config.name}_producer",
        num_workers=_PRODUCER_NUM_WORKERS,
        prefetch_factor=1,
        dataloader_worker_batch_size=_UMI_TOKENS_L1_PRODUCER_WORKER_BATCH_SIZE,
        rolling_fragment_low_transitions=24_000,
        rolling_fragment_target_transitions=30_000,
        rolling_fragment_emergency_transitions=17_000,
        rolling_fragment_mandatory_free_bytes=8 * 1024**3,
    )


def _shared_datasets() -> tuple[JointLeRobotSubSpec, ...]:
    """Sources in catalog order. The first five share prompt variants, and all encode text online."""
    lerobot_root = f"{_EUROPE}/lerobot"
    reencoded_root = f"{lerobot_root}/per_camera_true_aspect"
    variant_path = f"{_EUROPE}/ltx25_text_features_prompt_variants_v2/prompt_variants.json"

    def with_variants(
        factory: DataConfigFactory, *, weight: float = 1.0, start_stride: int | None = None
    ) -> JointLeRobotSubSpec:
        return JointLeRobotSubSpec(
            factory=factory,
            weight=weight,
            start_stride=start_stride,
            prompt_variants_path=variant_path,
        )

    return (
        with_variants(
            RoboCoinLeRobotDataConfig(
                assets=AssetsConfig(asset_id="robocoin"),
                discover_root=f"{reencoded_root}/RoboCOIN",
                discover_split="train",
                static_clip_filter=StaticClipFilter(),
                # Both subtask vocabularies misalign action labels and video boundaries.
                exclude_repos=frozenset({"Cobot_Magic_pour_water_a"}),
                use_eef=True,
                rl_mode=False,
                unified_action_space_mapping=_state_action_spaces.ROBOCOIN_EEF_QUAT_ACTION_TO_BIMANUAL_EEF_20D,
                unified_state_mapping=_state_action_spaces.ROBOCOIN_EEF_QUAT_STATE_TO_BIMANUAL_EEF_16D,
                image_views=_row_views(("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")),
            ),
            weight=0.5,
        ),
        with_variants(
            AgiBotWorldLeRobotDataConfig(
                assets=AssetsConfig(asset_id="agibot_world"),
                discover_root=lerobot_root,
                discover_split="train",
                static_clip_filter=StaticClipFilter(),
                composite_paradigm_suffix="",
                rl_mode=False,
                unified_action_space_mapping=_state_action_spaces.AGIBOT_ACTION_TO_BIMANUAL_EEF_20D,
                unified_state_mapping=_state_action_spaces.AGIBOT_STATE_TO_BIMANUAL_EEF_16D,
                camera_motion_filter=CameraMotionFilter(
                    base_linear_velocity_threshold=0.005,
                    base_angular_velocity_threshold=0.01,
                    head_camera_yaw_range_threshold=0.01,
                    window_seconds=_CAMERA_MOTION_WINDOW_SECONDS,
                    history_seconds=_CAMERA_MOTION_HISTORY_SECONDS,
                    drop_episode_on_any_base_motion=False,
                    drop_episode_on_any_head_rotation=False,
                ),
                image_views=_row_views(("top_head", "hand_left", "hand_right")),
            ),
            weight=0.5,
        ),
        with_variants(
            MolmoYamLeRobotDataConfig(
                assets=AssetsConfig(asset_id="molmo_yam"),
                discover_root=f"{reencoded_root}/molmo_yam",
                discover_split="train",
                static_clip_filter=StaticClipFilter(),
                composite_videos=False,
                apply_forward_kinematics=True,
                use_annotated_prompts=True,
                rl_mode=False,
                unified_action_space_mapping=_state_action_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
                unified_state_mapping=_state_action_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
                image_views=_row_views(("top", "left", "right")),
            ),
        ),
        with_variants(
            AbcLeRobotDataConfig(
                assets=AssetsConfig(asset_id="abc_130k"),
                discover_root=f"{reencoded_root}/abc_130k",
                discover_split="train",
                static_clip_filter=StaticClipFilter(),
                composite_videos=False,
                ee_pose_only=True,
                subtask_prompts=True,
                # ABC's stations carry linear and crank grippers, whose grasp points differ.
                gripper_types_path=f"{_EUROPE}/abc_130k_gripper_types/labels.json",
                # The shared ABC source uses a 30 fps grid. The video mix
                # and the configs after it check each episode's timing instead.
                reads_without_episode_timing=True,
                apply_forward_kinematics=True,
                rl_mode=False,
                unified_action_space_mapping=_state_action_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
                unified_state_mapping=_state_action_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
                image_views=_row_views(("top", "left", "right")),
            ),
        ),
        with_variants(
            AgiBotBetaLeRobotDataConfig(
                assets=AssetsConfig(asset_id="agibot_beta"),
                discover_root=f"{reencoded_root}/AgiBotWorld-Beta-lerobot-3cam-row",
                static_clip_filter=StaticClipFilter(),
                unified_action_space_mapping=_state_action_spaces.AGIBOT_BETA_ACTION_TO_BIMANUAL_EEF_20D,
                unified_state_mapping=_state_action_spaces.AGIBOT_BETA_STATE_TO_BIMANUAL_EEF_16D,
                camera_motion_filter=AgiBotBetaCameraMotionFilter(
                    base_linear_velocity_threshold=0.005,
                    waist_position_range_threshold=0.05,
                    window_seconds=_CAMERA_MOTION_WINDOW_SECONDS,
                    history_seconds=_CAMERA_MOTION_HISTORY_SECONDS,
                    drop_episode_on_any_camera_motion=False,
                ),
                rl_mode=False,
                image_views=_row_views(("head", "hand_left", "hand_right")),
            ),
            weight=0.5,
            start_stride=1,
        ),
        # WorldEngine records a single prompt per task.
        JointLeRobotSubSpec(
            factory=WorldEngineLeRobotDataConfig(
                assets=AssetsConfig(asset_id="worldengine"),
                discover_root=f"{lerobot_root}/per_camera_reencoded/WorldEngine",
                discover_split="train",
                static_clip_filter=StaticClipFilter(),
                apply_forward_kinematics=True,
                rl_mode=False,
                unified_action_space_mapping=_state_action_spaces.YAM_ACTION_TO_BIMANUAL_EEF_20D,
                unified_state_mapping=_state_action_spaces.YAM_STATE_TO_BIMANUAL_EEF_16D,
                image_views=_row_views(("top", "left", "right")),
            ),
        ),
        # RoboMIND's Franka arm placement is estimated. The action mix excludes that setup.
        JointLeRobotSubSpec(
            factory=RoboMind2LeRobotDataConfig(
                assets=AssetsConfig(asset_id="robomind2"),
                discover_root=f"{lerobot_root}/robomind2_v2",
                discover_split="train",
                static_clip_filter=StaticClipFilter(),
                rl_mode=False,
                image_views=_row_views(("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")),
            ),
        ),
        JointLeRobotSubSpec(
            factory=FineArtLeRobotDataConfig(
                assets=AssetsConfig(asset_id="fineart"),
                discover_root=f"{lerobot_root}/fineart",
                discover_split="train",
                image_views=_row_views(("cam_high", "cam_left_wrist", "cam_right_wrist")),
                static_clip_filter=StaticClipFilter(),
                rl_mode=False,
            ),
        ),
        JointLeRobotSubSpec(
            factory=RealSourceLeRobotDataConfig(
                assets=AssetsConfig(asset_id="realsource"),
                discover_root=f"{lerobot_root}/realsource",
                discover_split="train",
                image_views=_row_views(("cam_high_rgb", "cam_left_wrist_rgb", "cam_right_wrist_rgb")),
                static_clip_filter=StaticClipFilter(),
                rl_mode=False,
            ),
        ),
    )


def exploration_config(name: str) -> TrainConfig:
    """The episode explorer uses the shared camera grid and source prompts without any training objective."""
    subs = tuple(
        dataclasses.replace(
            sub, factory=dataclasses.replace(sub.factory, drop_frames_without_future_terminal_label=False)
        )
        if isinstance(sub.factory, AgiBotBetaLeRobotDataConfig)
        else sub
        for sub in _shared_datasets()
    )
    return TrainConfig(
        name=name,
        model=_joint_config.JointVideoModelConfig(
            backbone=_ltx_backbone(_EUROPE),
            action_horizon=_ACTION_HORIZON,
            value_loss_weight=0.0,
            video_loss_weight=0.0,
            **_LTX_MODEL_FIELDS,
        ),
        data=_joint_data(
            subs,
            skip_subtask_instructions=_VIDEO_SKIP_SUBTASK_INSTRUCTIONS,
            commanded_action_groups=("left_gripper", "right_gripper"),
            skip_norm_mask={"actions": (18, 19), "state": (14, 15)},
        ),
    )


def _video_datasets() -> tuple[tuple[JointLeRobotSubSpec, float], ...]:
    """Pair each video dataset with its balance multiplier so exclusions also remove the weight."""
    lerobot_root = f"{_EUROPE}/lerobot"
    video_only_factory_fields = {"rl_mode": False, "text_embeddings_dir": None}

    def with_agilex_cobot_magic_repos(sub: JointLeRobotSubSpec) -> JointLeRobotSubSpec:
        if not isinstance(sub.factory, RoboCoinLeRobotDataConfig):
            return sub
        return dataclasses.replace(
            sub,
            factory=dataclasses.replace(sub.factory, include_agilex_cobot_magic_repos=True),
            prompt_variant_free_dataset_prefixes=AGILEX_COBOT_MAGIC_DATASET_PREFIXES,
        )

    def with_abc_timing(sub: JointLeRobotSubSpec) -> JointLeRobotSubSpec:
        if not isinstance(sub.factory, AbcLeRobotDataConfig):
            return sub
        return dataclasses.replace(
            sub,
            factory=dataclasses.replace(
                sub.factory,
                reads_without_episode_timing=False,
                episode_timing_path=_ABC_EPISODE_TIMING,
                exclude_mistimed_episodes=True,
                read_double_rate_episodes=True,
                ee_pose_only=False,
                episode_exclusions_path=_ABC_EPISODE_EXCLUSIONS,
            ),
        )

    return (
        *((with_abc_timing(with_agilex_cobot_magic_repos(sub)), 1.0) for sub in _shared_datasets()),
        # TRI LBM trained in this mix as below; its data is not public, so it is left out of the release.
        # (
        #     JointLeRobotSubSpec(
        #         factory=TriLbmLeRobotDataConfig(
        #             assets=AssetsConfig(asset_id="tri_lbm"),
        #             discover_root=f"{lerobot_root}/tri_lbm",
        #             discover_split="train",
        #             keep_command_as_state_episodes=True,
        #             task_name_instructions_accepted=True,
        #             image_views=_row_views(("scene_left", "wrist_right", "wrist_left")),
        #             static_clip_filter=StaticClipFilter(),
        #             **video_only_factory_fields,
        #         ),
        #     ),
        #     1.0,
        # ),
        # RealOmin trained in this mix as below; the conversion it trained on is not public, so it is left out of the
        # release.
        # (
        #     JointLeRobotSubSpec(
        #         factory=_realomin.RealominLeRobotDataConfig(
        #             assets=AssetsConfig(asset_id="realomin"),
        #             discover_root=f"{lerobot_root}/realomin",
        #             discover_split="train",
        #             require_trusted_poses=False,
        #             image_views=_row_views(_realomin.CAMERA_LAYOUT),
        #             static_clip_filter=StaticClipFilter(),
        #             **video_only_factory_fields,
        #         ),
        #     ),
        #     1.0,
        # ),
        (
            JointLeRobotSubSpec(
                factory=_hifi_umi.HifiUmiLeRobotDataConfig(
                    assets=AssetsConfig(asset_id="hifi_umi"),
                    discover_root=f"{lerobot_root}/hifi_umi_2k",
                    discover_split="train",
                    image_views=_row_views(_hifi_umi.CAMERA_LAYOUT),
                    static_clip_filter=StaticClipFilter(),
                    **video_only_factory_fields,
                ),
            ),
            0.5,
        ),
        # DiverseUMI-1K trained in this mix as below; its data is not public, so it is left out of the release.
        # (
        #     JointLeRobotSubSpec(
        #         factory=_diverse_umi.DiverseUmiLeRobotDataConfig(
        #             assets=AssetsConfig(asset_id="diverse_umi"),
        #             discover_root=f"{lerobot_root}/diverse_umi_1k",
        #             discover_split="train",
        #             require_gripper_poses=False,
        #             condensed_tasks_path=f"{_EUROPE}/task_rewrites/diverse_umi_1k/condensed_tasks.json",
        #             image_views=_row_views(_diverse_umi.CAMERA_LAYOUT),
        #             static_clip_filter=StaticClipFilter(),
        #             **video_only_factory_fields,
        #         ),
        #     ),
        #     0.5,
        # ),
        (
            JointLeRobotSubSpec(
                factory=_human_1m.Human1mLeRobotDataConfig(
                    assets=AssetsConfig(asset_id="human_1m"),
                    discover_root=f"{lerobot_root}/human_1m_d0d4",
                    discover_split="train",
                    image_views=_row_views(_human_1m.CAMERA_LAYOUT),
                    **video_only_factory_fields,
                ),
            ),
            0.5,
        ),
        (
            JointLeRobotSubSpec(
                factory=HyEmbodiedLeRobotDataConfig(
                    assets=AssetsConfig(asset_id="hy_embodied"),
                    discover_root=f"{lerobot_root}/hy_embodied",
                    discover_split="train",
                    image_views=_row_views(_hy_embodied.CAMERA_LAYOUT),
                    static_clip_filter=StaticClipFilter(),
                    **video_only_factory_fields,
                ),
            ),
            _HY_EMBODIED_BALANCE_WEIGHT,
        ),
        (
            JointLeRobotSubSpec(
                factory=OpenNeoDataSingleArmLeRobotDataConfig(
                    assets=AssetsConfig(asset_id="openneodata_single"),
                    discover_root=f"{lerobot_root}/openneodata_single",
                    discover_split="train",
                    image_views=_row_views(_openneodata_single.CAMERA_LAYOUT),
                    static_clip_filter=StaticClipFilter(),
                    **video_only_factory_fields,
                ),
            ),
            1.0,
        ),
        (
            JointLeRobotSubSpec(
                factory=OpenNeoDataUmiLeRobotDataConfig(
                    assets=AssetsConfig(asset_id="openneodata_umi"),
                    discover_root=f"{lerobot_root}/openneodata_umi",
                    discover_split="train",
                    image_views=_row_views(_openneodata_umi.CAMERA_LAYOUT),
                    **video_only_factory_fields,
                ),
            ),
            0.5,
        ),
        (
            JointLeRobotSubSpec(
                factory=DroidSingleArmLeRobotDataConfig(
                    assets=AssetsConfig(asset_id="droid"),
                    discover_root=f"{lerobot_root}/droid_single",
                    discover_split="train",
                    image_views=_row_views(_droid_single.CAMERA_LAYOUT),
                    static_clip_filter=StaticClipFilter(),
                    **video_only_factory_fields,
                ),
            ),
            1.0,
        ),
    )


def _value_datasets() -> tuple[JointLeRobotSubSpec, ...]:
    """Flora goal transitions need terminal labels and episode timing in RL mode."""

    def rl_sub(sub: JointLeRobotSubSpec) -> JointLeRobotSubSpec:
        factory: Any = dataclasses.replace(sub.factory, rl_mode=True)
        if isinstance(factory, AgiBotBetaLeRobotDataConfig):
            # Beta's loader refuses RL mode on frames after an episode's last success label.
            factory = dataclasses.replace(factory, drop_frames_without_future_terminal_label=True)
        if isinstance(factory, AbcLeRobotDataConfig):
            # ABC reads its timing sidecar, leaving out its mistimed episodes, previously read on the 30 fps grid, and
            # the episodes whose wrist videos cannot be matched to their rows.
            factory = dataclasses.replace(
                factory,
                reads_without_episode_timing=False,
                episode_timing_path=_ABC_EPISODE_TIMING,
                exclude_mistimed_episodes=True,
                episode_exclusions_path=_ABC_EPISODE_EXCLUSIONS,
            )
        return dataclasses.replace(sub, factory=factory)

    return tuple(rl_sub(_integrate_sub_for_actions(sub)) for sub in _shared_datasets())


def _action_datasets() -> tuple[tuple[JointLeRobotSubSpec, float], ...]:
    """Train on usable cross-arm geometry and resolve timing from the frozen action data."""
    candidates = tuple(
        (sub, weight)
        for sub, weight in _video_datasets()
        if not isinstance(
            sub.factory,
            (
                _human_1m.Human1mLeRobotDataConfig,
                OpenNeoDataSingleArmLeRobotDataConfig,
                OpenNeoDataUmiLeRobotDataConfig,
                DroidSingleArmLeRobotDataConfig,
            ),
        )
    )
    return tuple(
        (_for_umi_proprio_action_expert(sub), weight)
        for sub, weight in _without_excluded_datasets(candidates, _UMI_CROSS_ARM_GEOMETRY_EXCLUSIONS)
    )


def _integrate_sub_for_actions(sub: JointLeRobotSubSpec) -> JointLeRobotSubSpec:
    """`sub` as the L1 action experts read it: AgiBot Beta keeps every frame, AgiBot World adds its PhysicalReasoning
    part and its ReinforcementLearning part's expert demonstrations and untyped archives (which have no prompt
    variants), and FineART's gripper actions carry no loss, since it recorded no commands."""
    factory: Any = sub.factory
    if isinstance(factory, AgiBotBetaLeRobotDataConfig):
        factory = dataclasses.replace(factory, drop_frames_without_future_terminal_label=False)
    if isinstance(factory, AgiBotWorldLeRobotDataConfig):
        factory = dataclasses.replace(
            factory,
            paradigms=(*factory.paradigms, "PhysicalReasoning", "ReinforcementLearning"),
            rl_trajectory_types=("ExpertDemonstration", "Untyped"),
        )
        return dataclasses.replace(
            sub,
            factory=factory,
            prompt_variant_free_dataset_prefixes=("agibot/PhysicalReasoning/", "agibot/ReinforcementLearning/"),
        )
    if isinstance(factory, FineArtLeRobotDataConfig):
        return dataclasses.replace(sub, factory=factory, unscored_action_groups=("left_gripper", "right_gripper"))
    return dataclasses.replace(sub, factory=factory)


def _without_excluded_datasets(
    subs_and_weights: tuple[tuple[JointLeRobotSubSpec, float], ...], exclusions: tuple[str, ...]
) -> tuple[tuple[JointLeRobotSubSpec, float], ...]:
    """`subs_and_weights` without the datasets `exclusions` name, each weight following its sub-dataset.

    An entry names a sub-dataset by its asset id; "<asset id>:<setup>" removes one RoboMIND 2.0 setup from the
    sub-dataset that reads it and drops the sub-dataset when no setup is left. An entry that matches nothing raises, so
    a stale name cannot leave a dataset in the mix unnoticed.
    """
    remaining = list(subs_and_weights)
    for entry in exclusions:
        asset_id, _, setup = entry.partition(":")
        matched = False
        kept: list[tuple[JointLeRobotSubSpec, float]] = []
        for sub, weight in remaining:
            factory: Any = sub.factory
            if factory.assets.asset_id != asset_id:
                kept.append((sub, weight))
                continue
            if not setup:
                matched = True
                continue
            if setup not in getattr(factory, "setups", ()):
                kept.append((sub, weight))
                continue
            matched = True
            remaining_setups = tuple(name for name in factory.setups if name != setup)
            if remaining_setups:
                narrowed = dataclasses.replace(factory, setups=remaining_setups)
                kept.append((dataclasses.replace(sub, factory=narrowed), weight))
        if not matched:
            raise ValueError(f"Exclusion {entry!r} matches no sub-dataset of the mix.")
        remaining = kept
    return tuple(remaining)


def _for_umi_proprio_action_expert(sub: JointLeRobotSubSpec) -> JointLeRobotSubSpec:
    """Require recorded poses and apply per-robot calibration and quality filters for action supervision."""
    sub = _integrate_sub_for_actions(sub)
    factory: Any = sub.factory
    if isinstance(factory, AgiBotBetaLeRobotDataConfig):
        assert factory.camera_motion_filter is not None, "Beta's glitch checks belong to its camera-motion filter."
        factory = dataclasses.replace(
            factory,
            camera_motion_filter=dataclasses.replace(
                factory.camera_motion_filter,
                lift_median_filter_frames=_BETA_LIFT_MEDIAN_FILTER_FRAMES,
                end_height_spike_threshold_meters=_BETA_END_HEIGHT_SPIKE_THRESHOLD_METERS,
                end_height_spike_median_frames=_BETA_END_HEIGHT_SPIKE_MEDIAN_FRAMES,
            ),
            episode_exclusion_table_path=_BETA_EXCLUDED_EPISODES_TABLE,
        )
    elif isinstance(factory, RoboCoinLeRobotDataConfig):
        factory = dataclasses.replace(
            factory,
            joint_exclusion_table_path=_ROBOCOIN_EPISODES_TABLE,
        )
    elif isinstance(factory, AbcLeRobotDataConfig):
        factory = dataclasses.replace(
            factory,
            ee_pose_only=False,
            read_double_rate_episodes=False,
            episode_timing_path=_FROZEN_ABC_EPISODE_TIMING,
            episode_exclusions_path=_FROZEN_ABC_EPISODE_EXCLUSIONS,
            rig_table_path=f"{_R2C_TABLES_DIR}/abc_rig_table_r2c.parquet",
            rig_table_statuses=ABC_RIG_TABLE_VALUE_STATUSES,
        )
    elif isinstance(factory, RealSourceLeRobotDataConfig):
        factory = dataclasses.replace(
            factory,
            arm_placement="audited",
            episode_unit_table_path=f"{_R2C_TABLES_DIR}/rs_rig_table_r2c.parquet",
            excluded_camera_serials=_REALSOURCE_EXCLUDED_CAMERA_SERIALS,
        )
    elif isinstance(factory, FineArtLeRobotDataConfig):
        factory = dataclasses.replace(factory, arm_placement="audited")
    elif type(factory) is RoboMind2LeRobotDataConfig:
        if "franka" in factory.setups:
            factory = dataclasses.replace(factory, franka_arm_placement="audited")
    elif isinstance(factory, WorldEngineLeRobotDataConfig):
        factory = dataclasses.replace(
            factory,
            arm_placement="audited",
            arm_geometry_table_path=f"{_R2C_TABLES_DIR}/worldengine_r2_table_r2c.parquet",
            arm_geometry_table_version="v1",
        )
    # RealOmin, left out of the release, took its strict settings here:
    # elif isinstance(factory, _realomin.RealominLeRobotDataConfig):
    #     factory = dataclasses.replace(
    #         factory, require_trusted_poses=True, registration_filter=AUDITED_REGISTRATION_FILTER
    #     )
    return dataclasses.replace(sub, factory=factory)


def _training_data(subs: tuple[JointLeRobotSubSpec, ...], *, assets_dir: str, **fields: Any) -> JointLeRobotDataConfig:
    """Use the same clip layout, online prompt encoder and crop convention for all three objectives."""
    return _joint_data(
        subs,
        assets=AssetsConfig(asset_id="joint", assets_dir=assets_dir),
        skip_subtask_instructions=_VIDEO_SKIP_SUBTASK_INSTRUCTIONS,
        online_text_encoder=LtxTextEncoderConfig(
            encoder_path=f"{_ARGUS_BUCKET}/ltx25_text_encoder",
            projection_path=f"{_EUROPE}/ltx25_backbone/text_projection.npz",
        ),
        now_next_prompts=True,
        **fields,
    )


def _now_next_inputs(*, frozen: bool) -> dict[str, Any]:
    """Action training uses immutable copies of the video model's prompt tables."""
    return {
        "camera_crop": _head_camera_crop((0.9, 0.95), geometry="tile_aspect"),
        "argus_step_tables_dir": _FROZEN_ARGUS_STEP_TABLES if frozen else _ARGUS_CLOCKFIX_STEP_TABLES,
        "argus_step_tables": _ARGUS_TABLES,
        "argus_step_arm_prefix_tables": _ARM_PREFIX_STEP_TABLES,
        "flora_step_tables_dir": _FROZEN_FLORA_STEP_TABLES if frozen else _FLORA_STEP_TABLES,
        "flora_step_tables": _FLORA_V2_TABLES,
        "flora_step_probability": _FLORA_PROBABILITY_WITH_ARGUS,
    }


def _trainer_fields(name: str, bucket: str, *, local_cache: str) -> dict[str, Any]:
    """Shared latent queue, host memory budgets, checkpoint and logging settings."""
    return {
        "name": name,
        "optimizer_state_dtype": "bfloat16",
        "compute_grad_norm_metrics": False,
        "fsdp_devices": 32,
        "num_workers": 14,
        "prefetch_factor": 1,
        "joint_sampler_without_replacement": True,
        "latent_queue": LatentQueueConfig(root=f"{bucket}/latent_queues/{name}", num_consumer_hosts=64),
        "rolling_fragment_cache_root": f"/dev/shm/optimist_rolling_fragments/{name}",
        "rolling_fragment_low_transitions": 24_000,
        "rolling_fragment_target_transitions": 30_000,
        "rolling_fragment_emergency_transitions": 17_000,
        "rolling_fragment_mandatory_free_bytes": 8 * 1024**3,
        "rolling_fragment_require_full_epoch": False,
        "data_loader_shared_array_directory": f"{local_cache}/optimist_shared_arrays/{name}",
        "data_loader_shared_array_minimum_free_bytes": 16 * 1024**3,
        "data_loader_dataset_cache_directory": f"{local_cache}/optimist_dataset_cache/{name}",
        "data_loader_dataset_cache_mirror": f"{bucket}/dataset_cache/{name}",
        "checkpoint_base_dir": f"{bucket}/checkpoints",
        "save_interval": 2_500,
        "log_interval": 200,
        "validation_mode": "disabled",
        "num_val_trajectories": 0,
        "plot_interval": 5_000_000,
    }


def _video_trainer() -> TrainConfig:
    """Train the video backbone with current and next steps and extra samples near mistakes."""
    name = LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME
    subs, weights = zip(*_video_datasets(), strict=True)
    steps = 20_000
    return TrainConfig(
        **_trainer_fields(name, _EUROPE, local_cache="/tmp"),
        model=_joint_config.JointVideoModelConfig(
            backbone=_ltx_backbone(_EUROPE),
            action_horizon=30,
            value_loss_weight=0.0,
            flow_loss_weight=0.0,
            mask_absent_cameras=True,
            mask_absent_grippers=True,
            num_latent_text_slots=1,
            latent_text_history_prompts=False,
            **_LTX_MODEL_FIELDS,
        ),
        data=_training_data(
            subs,
            assets_dir=_VIDEO_NORM_STATS,
            skip_norm_mask={"actions": (18, 19), "state": (14, 15)},
            commanded_action_delays="measured",
            resolved_datasets_path=f"{_EUROPE}/rolling_fragment_plans/{name}/resolved-datasets.json",
            **_now_next_inputs(frozen=False),
        ),
        weight_loader=weight_loaders.PretrainedVideoBackboneWeightLoader(
            params_path=f"{_EUROPE}/ltx25_backbone/params"
        ),
        freeze_filter=nnx.All(nnx.Param, _nnx_utils.PathRegex(".*(vae|text_connector).*")),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=2_000, peak_lr=1e-4, decay_steps=steps, decay_lr=1e-6),
        optimizer=_optimizer.AdamW(weight_decay=1e-5),
        num_train_steps=steps,
        batch_size=2048,
        ema_decay=0.9995,
        fsdp_prefer_leading_axis=True,
        rolling_fragment_dataset_balance=RollingFragmentDatasetBalance(exponent=0.5, sub_dataset_weights=weights),
        rolling_fragment_upsampling=tuple(
            RollingFragmentUpsampling(windows_path=path, num_extra_copies=_MISTAKE_EXTRA_COPIES)
            for path in _MISTAKE_WINDOWS
        ),
        **rolling_fragment_plan(_NOW_NEXT_MISTAKES_PLAN_DIR, _NOW_NEXT_MISTAKES_CATALOG_ID, _NOW_NEXT_MISTAKES_PLAN_ID),
    )


def _expert_model(
    mot: types.ModuleType, experts: tuple[Any, ...], **fields: Any
) -> _joint_config.JointVideoModelConfig:
    """Full-depth experts read the frozen observation and clean future at every block."""
    return _joint_config.JointVideoModelConfig(
        backbone=_ltx_backbone(_EUROPE),
        action_horizon=_ACTION_HORIZON,
        video_loss_weight=0.0,
        expert_video_conditioning="dataset_t0",
        backbone_feature_depth=_LTX_NUM_BLOCKS,
        mot_config=mot.MoTSpec(experts=experts),
        mask_absent_cameras=True,
        **_LTX_MODEL_FIELDS,
        **fields,
    )


def _expert_fields(name: str, bucket: str, params_path: str) -> dict[str, Any]:
    return {
        **_trainer_fields(name, bucket, local_cache="/dev/shm"),
        "weight_loader": weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path=params_path, restore_destination_only=True
        ),
        "freeze_filter": MOT_EXPERTS_ONLY_FREEZE_FILTER,
        "fsdp_replicate_path_regex": ".*vae.*",
        "rolling_fragment_video_cache_bytes": None,
        "train_actions_on_abc_video_prompts": True,
    }


def _iql_trainer(mot: types.ModuleType) -> TrainConfig:
    """Q sees the future video. V sees the current observation. Neither sees actions or the next prompt."""
    name = LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME
    subs = _value_datasets()
    data = _training_data(
        subs,
        assets_dir=f"{_EUROPE}/norm_stats/{LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME}",
        skip_norm_mask={"actions": (18, 19), "state": (14, 15)},
        commanded_action_groups=("left_gripper", "right_gripper"),
        commanded_action_delays="measured",
        resolved_datasets_path=f"{_EUROPE}/rolling_fragment_plans/{name}/resolved-datasets.json",
        argus_step_tables=frozenset(),
        flora_step_tables_dir=_FLORA_STEP_TABLES,
        flora_step_tables=frozenset(sub.factory.dataset_kind for sub in subs),
        flora_step_probability=1.0,
        flora_step_returns=True,
        flora_step_goals_dir=_FLORA_STEP_GOALS,
        mask_value_loss_on_truncation=True,
        now_prompts_without_next=True,
    )
    obs = mot.MoTSourceSpec(gradient="stop_gradient")
    q = mot.MoTExpertSpec(
        name=_joint_config.IQL_Q_EXPERT_NAME,
        hidden_dim=_EXPERT_HIDDEN_DIM,
        ffn_dim=4096,
        attention_sources=(obs, mot.MoTSourceSpec(stream="video", gradient="stop_gradient")),
        token_inputs=(),
        num_layers=_LTX_NUM_BLOCKS,
    )
    v = dataclasses.replace(q, name=_joint_config.IQL_V_EXPERT_NAME, attention_sources=(obs,))
    target_q = dataclasses.replace(q, name=_joint_config.IQL_TARGET_Q_EXPERT_NAME, polyak_target_of=q.name)
    steps = 20_000
    return TrainConfig(
        **_expert_fields(name, _EUROPE, _PDD_STUDENT_PARAMS),
        data=data,
        model=_expert_model(
            mot,
            (q, v, target_q),
            num_latent_text_slots=1,
            external_successor_observation_latents=True,
            value_function_config=_value_function.IQLReadoutValueFunctionConfig(
                network_config=_precomputed_network.PrecomputedFeaturesNetworkConfig(
                    feature_dim=_EXPERT_HIDDEN_DIM, action_horizon=_ACTION_HORIZON
                ),
                head_config=_heads.RegressionHeadConfig(),
                expectile=0.7,
                discount=data.discount,
                target_decay=0.995,
            ),
        ),
        batch_size=512,
        num_train_steps=steps,
        lr_schedule=_optimizer.CosineDecaySchedule(peak_lr=1e-4 * (512 / 256) ** 0.5, decay_steps=steps, decay_lr=1e-6),
        optimizer=_optimizer.AdamW(weight_decay=1e-5, clip_gradient_norm=None),
        rolling_fragment_dataset_balance=RollingFragmentDatasetBalance(exponent=0.5),
        **rolling_fragment_plan(
            _IQL_VALUE_EXPERTS_ON_PDD_PLAN_DIR, _IQL_VALUE_EXPERTS_ON_PDD_CATALOG_ID, _IQL_VALUE_EXPERTS_ON_PDD_PLAN_ID
        ),
    )


def _own_motion_trainer(mot: types.ModuleType) -> TrainConfig:
    """Train the L1 action expert from wrist-frame motion and frozen teacher features."""
    name = LTX25_OWN_MOTION_NOW_NEXT_NAME
    bucket = _EU_MODELS
    norm_stats_dir = f"{bucket}/norm_stats/{name}"
    subs, weights = zip(*_action_datasets(), strict=True)
    state_dims = tuple(range(16))
    action_bound = (-ACTION_QUANTILE_CLIP_BOUND, ACTION_QUANTILE_CLIP_BOUND)
    history = _joint_config.StateHistorySpec(
        lag_seconds=_UMI_PROPRIO_HISTORY_LAG_SECONDS,
        scaling_path=f"{norm_stats_dir}/{_UMI_PROPRIO_STATS_FILENAME}",
        encoder_hidden_dim=_UMI_PROPRIO_ENCODER_HIDDEN_DIM,
        variant="chronological_own_motion",
    )
    flow = mot.MoTExpertSpec(
        name="flow",
        hidden_dim=_EXPERT_HIDDEN_DIM,
        ffn_dim=4096,
        attention_sources=(
            mot.MoTSourceSpec(gradient="stop_gradient"),
            mot.MoTSourceSpec(stream="video", gradient="stop_gradient"),
        ),
        token_inputs=(mot.MoTNoisedActionTokenInputSpec(),),
        readouts=(),
        velocity_heads=(mot.MoTVelocityHeadSpec(),),
        modulation="adaln",
        timestep_conditioning=mot.MoTTimestepConditioningSpec(),
        num_layers=_LTX_NUM_BLOCKS,
    )
    return TrainConfig(
        **_expert_fields(name, bucket, _FROZEN_NOW_NEXT_MISTAKES_VIDEO_MODEL_PARAMS),
        exp_name=_OWN_MOTION_EXP_NAME,
        project_name=_UMI_PROPRIO_PROJECT_NAME,
        model=_expert_model(
            mot,
            (flow,),
            predict_actions=True,
            value_loss_weight=0.0,
            action_objective="l1_regression",
            action_gripper_conditioning=True,
            expert_history=_joint_config.ExpertHistoryConfig(state=history),
            num_latent_text_slots=1,
            latent_text_history_prompts=False,
        ),
        data=_training_data(
            subs,
            assets_dir=norm_stats_dir,
            action_space_spec=_state_action_spaces.UNIFIED_BIMANUAL_EEF_20D_WRIST_FRAME_ACTION_SPEC,
            commanded_action_groups=("left_gripper", "right_gripper"),
            state_history_lag_rounding="nearest_frame",
            normalization_scheme="quantile",
            skip_norm_mask={"actions": (18, 19), "state": state_dims, "next_state": state_dims},
            clip_normalized_bounds={
                "state": (-5.0, 5.0),
                "actions": action_bound,
                "next_state": (-5.0, 5.0),
                "next_actions": action_bound,
            },
            now_next_step_rule="covering_step_only",
            **_now_next_inputs(frozen=True),
        ),
        batch_size=1024,
        num_train_steps=_OWN_MOTION_NUM_TRAIN_STEPS,
        lr_schedule=_optimizer.CosineDecaySchedule(
            peak_lr=2e-4, decay_steps=_OWN_MOTION_NUM_TRAIN_STEPS, decay_lr=1e-6
        ),
        optimizer=_optimizer.AdamW(weight_decay=1e-5),
        rolling_fragment_dataset_balance=RollingFragmentDatasetBalance(exponent=0.5, sub_dataset_weights=weights),
        **rolling_fragment_plan(
            f"{bucket}/rolling_fragment_plans/{name}/{_OWN_MOTION_PLAN_NAME}",
            _OWN_MOTION_CATALOG_ID,
            _OWN_MOTION_PLAN_ID,
        ),
    )


# =============================================================================
# PDD: the now/next mistakes video model distilled to 4 and 8 guidance-free passes
# =============================================================================

_NOW_NEXT_MISTAKES_FINAL_PARAMS = (
    f"{_EUROPE}/checkpoints/{LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME}/{LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME}/42/19999/params"
)
# LTX-2.5's default negative prompt, as served (`_yam_serve_twin`).
_LTX_NEGATIVE_PROMPT_EMBEDDINGS = f"{_EUROPE}/pdd/uncond_ltx_negative.npy"


def _pdd_student(video: TrainConfig) -> TrainConfig:
    """Distill the EMA teacher into a student that samples in four or eight unguided passes.

    The student uses the teacher's grid and input mixture with a separate latent queue.
    """
    name = LTX25_DISTILL_NAME
    video_model: Any = video.model
    return override(
        video,
        name=name,
        model=dataclasses.replace(
            video_model,
            pdd=_pdd.PddConfig(
                teacher_params_path=_NOW_NEXT_MISTAKES_FINAL_PARAMS,
                negative_text_embeddings_path=_LTX_NEGATIVE_PROMPT_EMBEDDINGS,
                grid_shift=video_model.backbone.train_shift,
            ),
            backbone=dataclasses.replace(video_model.backbone, validation_solver="pdd", validation_num_steps=4),
        ),
        weight_loader=weight_loaders.PddStudentWeightLoader(params_path=_NOW_NEXT_MISTAKES_FINAL_PARAMS),
        ema_decay=None,
        # The held-out loss is the flow-matching loss, which a PDD student does not train.
        heldout_loss_queue=None,
        heldout_loss_interval=0,
        optimizer_state_dtype="float32",
        lr_schedule=_optimizer.ConstantSchedule(lr=1e-5),
        optimizer=_optimizer.AdamW(b1=0.9, b2=0.99, eps=1e-8, weight_decay=0.0, clip_gradient_norm=1.0),
        num_train_steps=250,
        save_interval=25,
        keep_period=25,
        log_interval=1,
        **{"latent_queue.root": f"{_EUROPE}/latent_queues/{name}"},
    )


# =============================================================================
# The own-motion L1 action expert on the PDD-distilled now/next video model
# =============================================================================

LTX25_OWN_MOTION_PDD_NAME = "optimist_action"
_OWN_MOTION_PDD_EXP_NAME = LTX25_OWN_MOTION_PDD_NAME


def _own_motion_expert_on_pdd_video(own_motion: TrainConfig, pdd_student: TrainConfig) -> TrainConfig:
    """Train fresh action experts on the frozen trunk and heads of a distilled video model.

    The data, rolling-fragment plan, normalization statistics and schedule come from `own_motion`. The VAE and
    text features are unchanged, so both recipes can read the same latent bundles. This run has its own queue,
    caches, mirror and checkpoints.

    Restore `backbone` and `pdd_heads` from a frozen copy of the student's last online weights. PDD keeps no EMA.
    The expert loss needs no teacher. The freeze filter keeps the restored weights fixed while the experts train.

    Training only needs backbone features and omits the video output projection and final modulation table.
    For serving, `scripts/merge_experts_serve_checkpoint.py` checks the frozen weights and restores the full
    student backbone and PDD heads. `_own_motion_pdd_yam_serve` selects the PDD solver without classifier-free
    guidance or an observation cache.
    """
    name = LTX25_OWN_MOTION_PDD_NAME
    bucket = _EU_MODELS
    student_model: Any = pdd_student.model
    student_pdd = student_model.pdd
    assert _pdd.distills(student_pdd)
    assert own_motion.latent_queue is not None
    last_save_step = pdd_student.num_train_steps - 1
    return override(
        own_motion,
        name=name,
        exp_name=_OWN_MOTION_PDD_EXP_NAME,
        weight_loader=weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path=f"{bucket}/checkpoints/frozen/{pdd_student.name}/{pdd_student.seed}/{last_save_step}/params",
            restore_destination_only=True,
        ),
        rolling_fragment_cache_root=f"/dev/shm/optimist_rolling_fragments/{name}",
        data_loader_shared_array_directory=f"/dev/shm/optimist_shared_arrays/{name}",
        data_loader_dataset_cache_directory=f"/dev/shm/optimist_dataset_cache/{name}",
        data_loader_dataset_cache_mirror=f"{bucket}/dataset_cache/{name}",
        **{
            "latent_queue.root": f"{bucket}/latent_queues/{name}",
            "model.pdd": dataclasses.replace(
                student_pdd, distill=False, teacher_params_path=None, negative_text_embeddings_path=None
            ),
        },
    )


# =============================================================================
# Serving twins whose server builds each latent's prompt from the request's prompt schedule
# =============================================================================

# Where the serve host keeps the LTX-2.5 Gemma 4 text encoder (`text_encoder/` and `tokenizer/`) and the projection of
# its features, which the server encodes each request's prompts with.
_YAM_SERVE_TEXT_ENCODER = f"{_MERGED_SERVE_ROOT}/ltx25_text_encoder"
_YAM_SERVE_TEXT_PROJECTION = f"{_MERGED_SERVE_ROOT}/text_projection.npz"
# The frame rate of the YAM datasets whose step tables prompted the video model (MolmoYAM's, which WorldEngine's
# matches): the rate the training loader rounded each latent's frame offsets up to whole frames at.
_YAM_LATENT_PROMPT_FPS = 30.0


def _yam_serve_checkpoint_dir(name: str, step: int) -> str:
    """Where the merged serve checkpoint of the run `name` at `step` sits on the serve host."""
    return f"{_MERGED_SERVE_ROOT}/checkpoints/{name}/{_YAM_SERVE_CHECKPOINT_SEED}/{step}"


def _yam_serve(
    experts: TrainConfig,
    *,
    name: str,
    step: int,
    latent_text_fields: dict[str, Any],
) -> TrainConfig:
    """Build a YAM policy using the expert's training geometry and its merged checkpoint.

    The checkpoint supplies normalization and a full video backbone for sampling. The expert
    still reads only the blocks it trained on. The server publishes the crop and pose history
    required from the client. Optimist-Base uses two rows for classifier-free guidance.
    The distilled action policy and its scorer override the guidance settings below.
    """
    if set(latent_text_fields) != set(_LATENT_TEXT_FIELDS):
        raise ValueError(
            f"latent_text_fields must set exactly {_LATENT_TEXT_FIELDS}, got {sorted(latent_text_fields)}."
        )
    (prediction_view,) = (view for view in experts.data.image_views if view.output_key == "prediction_video")
    experts_data = experts.data
    experts_model = experts.model
    checkpoint_dir = _yam_serve_checkpoint_dir(name, step)
    serve_data = YamMotInferenceDataConfig(
        assets=AssetsConfig(assets_dir=f"{checkpoint_dir}/assets", asset_id="joint"),
        text_embeddings_dir=None,
        image_views=(prediction_view,),
        tile_layout=prediction_view.tile_layout,
        action_space_spec=experts_data.action_space_spec,
        skip_norm_mask=experts_data.skip_norm_mask,
        clip_normalized_bounds=experts_data.clip_normalized_bounds,
        normalization_scheme=experts_data.normalization_scheme,
        **_serve_history_fields(experts),
    )
    return override(
        experts,
        name=name,
        weight_loader=weight_loaders.NoOpWeightLoader(),
        latent_queue=None,
        rolling_fragment_catalog_path=None,
        rolling_fragment_epoch_plan_path=None,
        rolling_fragment_host_runtime_directory=None,
        rolling_fragment_cache_root=None,
        rolling_fragment_repeat_epochs=False,
        # The merged checkpoint carries the experts' UMI statistics, which the merge checks by their digest.
        expert_proprio_stats_catalog_path=None,
        expert_proprio_stats_norm_stats_path=None,
        # A serve twin builds no data loader, so it keeps none of the trainer's local caches.
        data_loader_shared_array_directory=None,
        data_loader_shared_array_minimum_free_bytes=0,
        data_loader_dataset_cache_directory=None,
        data_loader_dataset_cache_mirror=None,
        # `get_config` rejects a bucket outside the serve host's region, so no bucket of the trainer's may remain.
        checkpoint_base_dir=f"{_MERGED_SERVE_ROOT}/checkpoints",
        fsdp_devices=1,
        validation_mode="disabled",
        num_val_trajectories=0,
        policy_metadata=serve_policy_metadata(
            experts,
            text_seq_len=experts_model.text_seq_len,
            num_latent_text_slots=latent_text_fields["num_latent_text_slots"],
            num_history_latents=experts_model.num_obs_latents,
            num_latents=len(experts_model.latent_covered_offsets),
            **_yam_request_metadata(experts_model, serve_data),
        ),
        data=serve_data,
        **{
            **{f"model.{field}": value for field, value in _YAM_SERVE_MODEL_FIELDS.items()},
            **{f"model.backbone.{field}": value for field, value in _YAM_SERVE_BACKBONE_FIELDS.items()},
            "model.backbone.backbone_kwargs_path": f"{_YAM_SERVE_BACKBONE_ASSETS}/metadata.json",
            "model.backbone.vae_params_path": f"{_YAM_SERVE_BACKBONE_ASSETS}/vae_params",
            "model.backbone.uncond_text_embeddings_path": f"{_YAM_SERVE_BACKBONE_ASSETS}/uncond_ltx_negative.npy",
            **{f"model.{field}": value for field, value in latent_text_fields.items()},
        },
    )


def _umi_proprio_yam_serve(
    umi_experts: TrainConfig,
    *,
    name: str,
    step: int,
    latent_text_fields: dict[str, Any],
) -> TrainConfig:
    """Load own-motion statistics from the merged checkpoint and use the YAM action rate."""
    checkpoint_dir = _yam_serve_checkpoint_dir(name, step)
    twin = _yam_serve(umi_experts, name=name, step=step, latent_text_fields=latent_text_fields)
    return override(
        twin,
        name=name,
        gradient_accumulation_steps=1,
        val_action_gen_interval=0,
        val_action_gen_holdout=False,
        **{
            "data.action_fps": _YAM_ACTION_FPS,
            "model.expert_history.state.scaling_path": f"{checkpoint_dir}/assets/{_UMI_PROPRIO_STATS_FILENAME}",
        },
    )


def _with_server_built_prompts(twin: TrainConfig, video: TrainConfig) -> TrainConfig:
    """Encode a single Now/Next prompt shared by all latents on the server."""
    video_data: Any = video.data
    assert not video_data.keep_subtask_instructions, "A keep list would change which step prompts count."
    assert video_data.online_text_encoder is not None
    return override(
        twin,
        name=twin.name,
        policy_metadata={
            **twin.policy_metadata,
            **latent_prompt_style_metadata(
                twin.model,
                latent_prompt_fps=_YAM_LATENT_PROMPT_FPS,
                skip_latent_prompts=video_data.skip_subtask_instructions,
                prompt_style=NOW_NEXT_FLORA_V2_PROMPT_STYLE,
                one_prompt_for_every_latent=True,
            ),
        },
        **{
            "data.online_text_encoder": dataclasses.replace(
                video_data.online_text_encoder,
                encoder_path=_YAM_SERVE_TEXT_ENCODER,
                projection_path=_YAM_SERVE_TEXT_PROJECTION,
            ),
            "data.latent_prompt_fps": _YAM_LATENT_PROMPT_FPS,
            "data.skip_latent_prompts": video_data.skip_subtask_instructions,
            "data.history_reads_current_step_slot": True,
            "data.one_prompt_for_every_latent": True,
        },
    )


_ACTION_SERVE_STEP = 99_999
LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME = f"{LTX25_OWN_MOTION_NOW_NEXT_NAME}_serve_tpu"
LTX25_OWN_MOTION_PDD_SERVE_NAME = f"{LTX25_OWN_MOTION_PDD_NAME}_serve_tpu"
LTX25_OWN_MOTION_NOW_NEXT_GPU_SERVE_NAME = f"{LTX25_OWN_MOTION_NOW_NEXT_NAME}_serve_gpu"
LTX25_OWN_MOTION_PDD_GPU_SERVE_NAME = f"{LTX25_OWN_MOTION_PDD_NAME}_serve_gpu"


def _umi_tokens_l1_yam_serve(
    umi_tokens_l1: TrainConfig,
    wider_mix_video: TrainConfig,
    *,
    name: str,
    step: int,
) -> TrainConfig:
    """Serve the action expert at `step` with prompts built from the video model's prompt schedule.

    The merged checkpoint supplies the video weights, expert weights and UMI normalization statistics. Requests
    include state history and its padding mask, as specified by `expert_history_contract`. All three cameras
    are present on the YAM rig, so serving needs no absent-camera mask.
    """
    twin = _umi_proprio_yam_serve(umi_tokens_l1, name=name, step=step, latent_text_fields=_FIVE_SLOT_PROMPTS)
    return override(
        _with_server_built_prompts(twin, wider_mix_video),
        name=name,
        **{"model.mask_absent_cameras": False},
    )


def _own_motion_pdd_yam_serve(
    own_motion_pdd: TrainConfig, pdd_student: TrainConfig, *, name: str, step: int
) -> TrainConfig:
    """`_umi_tokens_l1_yam_serve` of the own-motion expert on the PDD video model at `step`, whose futures come
    from `pdd_student`'s few-step sampler instead of a guided one.

    The merged checkpoint (`scripts/merge_experts_serve_checkpoint.py`) is `pdd_student`'s whole backbone (trunk and
    video output head) and `pdd_heads` with the experts of `own_motion_pdd`. The experts trained on that very trunk
    (their frozen copy is the student's, rounded to the model's dtype), so one trunk both generates the future and
    feeds the experts, where a separate generator would need two.

    The video is sampled the way the student is validated (`_pdd_student` sets `validation_solver="pdd"` and
    `validation_num_steps`): that many forward passes, each over the whole trunk with the heads fused over the pass's
    intervals, unguided because the student distilled the guided teacher, and with no observation cache (the sampler
    runs the whole backbone every pass). `serve_policy.py --policy.video-num-steps` serves another pass count the heads
    were trained for from the same checkpoint: it rebuilds the config with that `validation_num_steps` and republishes
    `video_sampler` (`with_pdd_video_passes`), so the published sampler is always the one that runs.

    One data-parallel row needs the serving mesh to have no data axis: `create_trained_policy` sets the model's
    `ici_data_parallelism` to the mesh's batch axis, which `ici_data_parallelism=1` here only matches when
    `--inference-tensor-devices` equals the host's chip count (4 on a v4-8). A smaller tensor axis leaves a data axis,
    which pads the single unguided candidate to two rows.
    """
    twin_model: Any = own_motion_pdd.model
    student_model: Any = pdd_student.model
    student_pdd = student_model.pdd
    assert _pdd.distills(student_pdd)
    assert twin_model.pdd == dataclasses.replace(
        student_pdd, distill=False, teacher_params_path=None, negative_text_embeddings_path=None
    ), "The experts' heads must be distilled on the grid the student's heads sample with."
    assert twin_model.zero_action_guidance_scale == 0.0, "The PDD sampler runs no zero-action branch."
    assert student_model.backbone.validation_solver == "pdd"
    num_passes = student_model.backbone.validation_num_steps
    student_pdd.block_nodes(num_passes)
    twin = _umi_tokens_l1_yam_serve(own_motion_pdd, pdd_student, name=name, step=step)
    sampling_twin = override(
        twin,
        name=name,
        **{
            "model.backbone.validation_solver": "pdd",
            "model.backbone.validation_num_steps": num_passes,
            "model.classifier_free_guidance_scale": 0.0,
            "model.classifier_free_guidance_rescale": 0.0,
            "model.ici_data_parallelism": 1,
            "model.ici_tensor_parallelism": -1,
        },
    )
    return override(
        sampling_twin,
        name=name,
        policy_metadata={**sampling_twin.policy_metadata, "video_sampler": video_sampler_metadata(sampling_twin.model)},
    )


def gpu_serve_step(name: str, step: int) -> str:
    return f"{GPU_SERVE_ROOT}/checkpoints/{name}/{_YAM_SERVE_CHECKPOINT_SEED}/{step}"


def _on_local_gpu(twin: TrainConfig, *, name: str, step: int) -> TrainConfig:
    """`twin` served from one GPU, every file read from `GPU_SERVE_ROOT` under the repository root.

    The root holds `ltx25_backbone/{metadata.json,vae_params}`, `uncond_ltx_negative{,.mask}.npy`, the text encoder at
    `ltx25_text_encoder/` with `text_projection.npz` (for a twin that encodes its prompts), and the checkpoint at
    `checkpoints/<name>/42/<step>`, whose assets hold the normalization statistics and, for experts that read a UMI
    state history, its statistics. One data-parallel row: serve with `serve_policy.py --inference-tensor-devices 1`.
    """
    checkpoint_dir = gpu_serve_step(name, step)
    local_backbone = _ltx_backbone(GPU_SERVE_ROOT)
    twin_data: Any = twin.data
    fields: dict[str, Any] = {
        "data.assets.assets_dir": f"{checkpoint_dir}/assets",
        "model.backbone.backbone_kwargs_path": local_backbone.backbone_kwargs_path,
        "model.backbone.vae_params_path": local_backbone.vae_params_path,
        "model.backbone.uncond_text_embeddings_path": f"{GPU_SERVE_ROOT}/uncond_ltx_negative.npy",
        "model.ici_data_parallelism": 1,
    }
    if twin_data.online_text_encoder is not None:
        fields["data.online_text_encoder"] = dataclasses.replace(
            twin_data.online_text_encoder,
            encoder_path=f"{GPU_SERVE_ROOT}/ltx25_text_encoder",
            projection_path=f"{GPU_SERVE_ROOT}/text_projection.npz",
        )
    if twin.model.expert_history.state is not None:
        fields["model.expert_history.state.scaling_path"] = f"{checkpoint_dir}/assets/{_UMI_PROPRIO_STATS_FILENAME}"
    return override(twin, name=name, checkpoint_base_dir=f"{GPU_SERVE_ROOT}/checkpoints", **fields)


# The step of `LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME` whose Q scores the PDD expert's candidates: its last save.
_IQL_VALUE_EXPERTS_ON_PDD_SERVE_STEP = 19_999
LTX25_IQL_VALUE_EXPERTS_ON_PDD_SERVE_NAME = f"{LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME}_serve_tpu"
LTX25_IQL_VALUE_EXPERTS_ON_PDD_GPU_SERVE_NAME = f"{LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME}_serve_gpu"


def _iql_value_experts_on_pdd_yam_serve(iql_on_pdd: TrainConfig, pdd_student: TrainConfig) -> TrainConfig:
    """`iql_on_pdd`'s Q expert scoring the futures that the PDD expert's serve twin (`_own_motion_pdd_yam_serve`)
    generates for a YAM request, beside it in one server (`serve_policy.py --policy.value-config`).

    The value model reads no actions and samples no video: it encodes the request's composite with its own VAE and
    runs its full 48-block trunk (the PDD student's, as in training) over the observation and a candidate's generated
    future, and Q scores the readout. The prompts are built server-side from the request as the PDD expert's twin
    builds them, from the same video model's text encoder, so that every latent reads the request's prompt; the
    server sends it "Now: <step>." alone, the only form the experts trained on. Its normalization statistics are the
    value checkpoint's own. Like the expert's twin it does not mask absent cameras: a YAM request has all three.
    """
    iql_model: Any = iql_on_pdd.model
    latent_text_fields = {field: getattr(iql_model, field) for field in _LATENT_TEXT_FIELDS}
    twin = _yam_serve(
        iql_on_pdd,
        name=LTX25_IQL_VALUE_EXPERTS_ON_PDD_SERVE_NAME,
        step=_IQL_VALUE_EXPERTS_ON_PDD_SERVE_STEP,
        latent_text_fields=latent_text_fields,
    )
    return override(
        _with_server_built_prompts(twin, pdd_student),
        name=LTX25_IQL_VALUE_EXPERTS_ON_PDD_SERVE_NAME,
        **{
            "model.backbone_feature_depth": iql_model.backbone_feature_depth,
            "model.classifier_free_guidance_scale": 0.0,
            "model.classifier_free_guidance_rescale": 0.0,
            "model.mask_absent_cameras": False,
            "model.backbone.vae_include_decoder": False,
            # One prompt slot, which every latent reads, so the history latents have no current-step slot of their own.
            "data.history_reads_current_step_slot": False,
        },
    )


# =============================================================================
# Release registry
# =============================================================================


def _make_ltx_configs() -> tuple[TrainConfig, ...]:
    """Load the optional MoT implementation only when building LTX recipes."""
    mot = importlib.import_module("maxdiffusion.models.joint.mot_config")
    teacher = _video_trainer()
    student = _pdd_student(teacher)
    iql = _iql_trainer(mot)
    base_action = _own_motion_trainer(mot)
    action = _own_motion_expert_on_pdd_video(base_action, student)
    base_policy = _umi_tokens_l1_yam_serve(
        base_action, teacher, name=LTX25_OWN_MOTION_NOW_NEXT_SERVE_NAME, step=_ACTION_SERVE_STEP
    )
    policy = _own_motion_pdd_yam_serve(action, student, name=LTX25_OWN_MOTION_PDD_SERVE_NAME, step=_ACTION_SERVE_STEP)
    scorer = _iql_value_experts_on_pdd_yam_serve(iql, student)
    return (
        teacher,
        student,
        iql,
        base_action,
        base_policy,
        _on_local_gpu(base_policy, name=LTX25_OWN_MOTION_NOW_NEXT_GPU_SERVE_NAME, step=_ACTION_SERVE_STEP),
        _umi_proprio_compute_norm_stats_twin(base_action),
        _v5e_sized_producer(base_action),
        action,
        _v5e_sized_producer(action),
        policy,
        _on_local_gpu(policy, name=LTX25_OWN_MOTION_PDD_GPU_SERVE_NAME, step=_ACTION_SERVE_STEP),
        scorer,
        _on_local_gpu(
            scorer, name=LTX25_IQL_VALUE_EXPERTS_ON_PDD_GPU_SERVE_NAME, step=_IQL_VALUE_EXPERTS_ON_PDD_SERVE_STEP
        ),
    )


CONFIGS = _make_ltx_configs() if maxdiffusion_mot_config_available() else ()
if CONFIGS and "OPTIMIST_MOLMO_ROOT" in os.environ:
    from optimist.training.config import molmo as _molmo

    CONFIGS = _molmo.apply(CONFIGS)
