"""A tiny LTX joint video model configuration and its timing, shared by the tests that build or inspect one."""

from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist.value_functions.value_function import MCValueFunctionConfig
from optimist.video_prediction import latent_descriptors as _descriptors
import optimist.video_prediction.backbones.ltx as _ltx
import optimist.video_prediction.joint.config as _joint_config

FRAME_STEP_SECONDS = 3.0 / 32
PIXEL_HEIGHT = 64
PIXEL_WIDTH = 128
LATENT_CHANNELS = 16
TEXT_SEQ_LEN = 8
TEXT_DIM = 64


def frames(*indices: int) -> tuple[float, ...]:
    return tuple(round(index * FRAME_STEP_SECONDS, 6) for index in indices)


OBS_CHUNKS = (frames(-16), frames(*range(-15, -7)), frames(*range(-7, 1)))
OBS_DESCRIPTORS = (_descriptors.VaeEncodeDescriptor(chunks=OBS_CHUNKS, emitted_slots=(0, 1, 2)),)
PRED_DESCRIPTORS = (
    _descriptors.VaeEncodeDescriptor(
        chunks=(*OBS_CHUNKS, *(frames(*range(start, start + 8)) for start in (1, 9, 17, 25))),
        emitted_slots=(3, 4, 5, 6),
    ),
)


def joint_model_config(tiny_metadata_path, **overrides) -> _joint_config.JointVideoModelConfig:
    kwargs = {
        "value_function_config": MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=64, action_horizon=4, action_conditioned=True),
            head_config=RegressionHeadConfig(),
        ),
        "backbone": _ltx.LtxBackboneSpec(
            backbone_kwargs_path=tiny_metadata_path,
            vae_params_path=tiny_metadata_path,
            latent_channels=LATENT_CHANNELS,
            text_seq_len=TEXT_SEQ_LEN,
            text_dim=TEXT_DIM,
            train_shift=_ltx.ltx_resolution_shift(7 * 2 * 4),
            validation_num_steps=2,
        ),
        "action_dim": 7,
        "action_horizon": 4,
        "pixel_height": PIXEL_HEIGHT,
        "pixel_width": PIXEL_WIDTH,
        "obs_num_frames": 17,
        "pred_num_frames": 32,
        "prediction_video_offsets": frames(*range(1, 33)),
        "obs_latent_descriptors": OBS_DESCRIPTORS,
        "pred_latent_descriptors": PRED_DESCRIPTORS,
        "dtype": "float32",
    }
    kwargs.update(overrides)
    return _joint_config.JointVideoModelConfig(**kwargs)
