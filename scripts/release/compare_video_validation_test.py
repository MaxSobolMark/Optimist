"""Compare retained video checkpoints using synthetic observations and a stand-in decoder."""

import dataclasses
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from optimist.training import config as _config
from optimist.training.config.configs import maxdiffusion_mot_config_available
import optimist.training.config.configs.ltx as _ltx
from optimist_data.data_configs.molmo_yam import MolmoYamLeRobotDataConfig
from optimist_data.molmo_yam_lerobot_dataset import MOLMO_YAM_CAMERA_KEYS
from scripts import compare_video_validation as _compare

pytestmark = pytest.mark.skipif(not maxdiffusion_mot_config_available(), reason="requires MaxDiffusion recipes")


@pytest.fixture
def video(tmp_path):
    """Use the retained video model with one independently discovered validation source."""
    video = _config._CONFIGS_DICT[_ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME]
    source = MolmoYamLeRobotDataConfig(
        discover_root=str(tmp_path),
        discover_split="val",
        image_views=tuple(
            dataclasses.replace(view, camera_layout=MOLMO_YAM_CAMERA_KEYS) for view in video.data.image_views
        ),
    )
    data = _config.JointLeRobotDataConfig(
        sub_datasets=(_config.JointLeRobotSubSpec(factory=source),),
        image_views=video.data.image_views,
        online_text_encoder=video.data.online_text_encoder,
    )
    return dataclasses.replace(video, data=data, rolling_fragment_dataset_balance=None)


def test_comparison_rejects_different_normalization_before_sample_loading(video):
    different = _config.override(video, name=video.name, **{"data.assets.assets_dir": "/different/stats"})
    with pytest.raises(ValueError, match="normalization assets"):
        _compare._require_matching_inputs(video, different)


def test_same_heldout_samples_masks_and_noise_reach_both_checkpoints(monkeypatch, video, tmp_path):
    args = _compare.CompareArgs(
        model_a=_compare.ModelSpec(video.name, str(tmp_path), 250),
        model_b=_compare.ModelSpec(video.name, str(tmp_path), 500),
        num_trajectories=1,
        include_vae=True,
        text_embeddings_dir=str(tmp_path / "prompts"),
        fsdp_devices=1,
        wandb_enabled=False,
    )
    samples = [
        {
            "_validation_traj_idx": np.array([0]),
            "repo_id": np.array(["test"]),
            "is_val_only": np.array([False]),
            "observation_video": np.full((1, 3, 1, 48, 96), value, dtype=np.float32),
            "prediction_video": np.zeros((1, 3, 2, 48, 96), dtype=np.float32),
            "text_embeddings": np.zeros((1, 3, 4)),
            "text_embeddings_mask": np.ones((1, 3), dtype=bool),
            "latent_text_masks": np.ones((1, 1, 3), dtype=bool),
            "latent_text_slots": np.zeros((1, 3), dtype=np.int32),
            "camera_present": np.array([[True, False, True]]),
            "actions": np.zeros((1, 2, 7)),
        }
        for value in (0.0, 1.0)
    ]
    reads = []
    draws = {250: [], 500: []}
    logged = []

    def create(data, assets_dirs, model):
        assert model.include_vae
        assert model.backbone.vae_include_decoder
        assert data.online_text_encoder is None
        assert data.sub_datasets[0].factory.text_embeddings_dir == args.text_embeddings_dir
        reads.append(data.sub_datasets[0].factory.discover_split)
        return object()

    def restore(config, directory, step, mesh, init_rng):
        def generate(batch, *, rng, **kwargs):
            assert kwargs["max_videos"] == 2
            sample = samples[len(draws[step])]
            for key in ("observation_video", "actions", "camera_present", "latent_text_masks", "latent_text_slots"):
                np.testing.assert_array_equal(batch[key], np.repeat(sample[key], 2, axis=0))
            draws[step].append(jax.random.key_data(rng).tobytes())
            return SimpleNamespace(predicted=np.zeros((2, 2, 48, 96, 3), dtype=np.uint8))

        return SimpleNamespace(
            config=config.model,
            generate_latents=generate,
            latents_to_videos_uint8=lambda predicted, **kwargs: [predicted],
        )

    monkeypatch.setattr(
        _config, "get_config", lambda name, *, transform_before_validation: transform_before_validation(video)
    )
    monkeypatch.setattr(type(video.data), "create", create)
    monkeypatch.setattr(
        _compare._lerobot_loader, "build_validation_datasets", lambda *a, **kw: SimpleNamespace(video_samples=samples)
    )
    monkeypatch.setattr(_compare.sharding, "data_parallel_width", lambda mesh: 2)
    monkeypatch.setattr(_compare._checkpoints, "restore_model", restore)
    monkeypatch.setattr(_compare._logging, "init_logging", lambda: None)
    monkeypatch.setattr(jax.config, "update", lambda *a: None)
    monkeypatch.setattr(jax, "clear_caches", lambda: None)
    monkeypatch.setattr(_compare.wandb, "init", lambda **kwargs: None)
    monkeypatch.setattr(_compare.wandb, "Video", lambda video, **kwargs: video)
    monkeypatch.setattr(_compare.wandb, "log", lambda data, **kwargs: logged.append(data))
    monkeypatch.setattr(_compare.wandb, "finish", lambda: None)
    _compare.main(args)
    assert reads == ["val"]
    assert video.data.online_text_encoder is not None
    assert video.data.sub_datasets[0].factory.discover_split == "val"
    assert video.data.sub_datasets[0].factory.text_embeddings_dir is None
    assert len(logged) == 1
    ((key, frames),) = logged[0].items()
    assert video.name in key
    # Both decoders emit black frames. Only the stamped predictions differ between the two panels.
    panel_a, panel_b = np.split(frames, 2, axis=-1)
    assert np.any(panel_a[:, :, :48] != panel_b[:, :, :48])
    np.testing.assert_array_equal(panel_a[:, :, 48:], panel_b[:, :, 48:])
    assert len(set(draws[250])) == 2
    assert draws[250] == draws[500]


def test_oversized_second_label_fails_before_either_checkpoint_is_restored(monkeypatch, video, tmp_path):
    args = _compare.CompareArgs(
        model_a=_compare.ModelSpec(video.name, str(tmp_path), 250, label="Teacher"),
        model_b=_compare.ModelSpec(video.name, str(tmp_path), 500, label="W" * 200),
        include_vae=True,
        text_embeddings_dir=str(tmp_path / "prompts"),
        fsdp_devices=1,
        wandb_enabled=False,
    )
    monkeypatch.setattr(
        _config, "get_config", lambda name, *, transform_before_validation: transform_before_validation(video)
    )
    monkeypatch.setattr(_compare._logging, "init_logging", lambda: None)
    monkeypatch.setattr(jax.config, "update", lambda *a: None)
    monkeypatch.setattr(
        _compare, "_materialise_validation_samples", lambda *a: [{"prediction_video": np.zeros((1, 3, 2, 48, 192))}]
    )
    monkeypatch.setattr(_compare._checkpoints, "restore_model", lambda *a: pytest.fail("Loaded a checkpoint"))
    monkeypatch.setattr(_compare.wandb, "init", lambda **kwargs: pytest.fail("Started a run with invalid labels"))
    with pytest.raises(ValueError, match="Model B label does not fit"):
        _compare.main(args)
