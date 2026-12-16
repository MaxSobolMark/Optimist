"""Exercise the teacher and distillation loaders with tiny joint models and real Orbax checkpoints."""

import dataclasses
from pathlib import Path
from unittest import mock

from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.training import init_state as _init
from optimist.training import sharding as _sharding
from optimist.training import utils as _utils
from optimist.training import weight_loaders as _loaders
from optimist.training.config.configs import ltx as _ltx
from scripts import convert_ltx25_backbone as _convert
from scripts import train_value_function as _trainer
from scripts.release import matrix_case as _matrix
from scripts.release import model_package as _package
from scripts.release import train as _train

_VIDEO = _ltx.LTX25_VIDEO_NOW_NEXT_MISTAKES_NAME
_STUDENT = _ltx.LTX25_DISTILL_NAME
pytestmark = pytest.mark.skipif(not _ltx.CONFIGS, reason="Video training requires MaxDiffusion")


def _tiny(name, root):
    recipe = next(recipe for recipe in _ltx.CONFIGS if recipe.name == name)
    return dataclasses.replace(_matrix._tiny(recipe, root), weight_loader=recipe.weight_loader)


def _save(step: Path, backbone: dict, **extra: dict) -> None:
    step.mkdir(parents=True)
    wrapped = jax.tree.map(lambda value: {"value": value}, {"backbone": backbone, **extra})
    _convert._save_params(step / "params", {"critic": {"params": wrapped}})


@pytest.fixture(scope="module")
def backbone(tmp_path_factory):
    config = _tiny(_VIDEO, tmp_path_factory.mktemp("shapes"))
    shapes = _init.init_train_state(config, jax.random.key(0), _sharding.make_mesh(1), resume=True)
    params = shapes.train_state.params.to_pure_dict()
    assert set(params) == {"backbone"}
    # Distinct, exactly representable values make accidental reinitialization visible even in the bf16 teacher.
    leaves, structure = jax.tree.flatten(params["backbone"])
    values = [np.full(leaf.shape, i % 255 + 1, np.float32) for i, leaf in enumerate(leaves)]
    return structure.unflatten(values)


@pytest.fixture
def package(tmp_path, monkeypatch, backbone):
    root = tmp_path / "Optimist-Base"
    expert = {"mot_experts": {0: {"readout": np.ones(2, dtype=np.float32)}}}
    _save(root / "policy/99999", {**backbone, **expert})
    # Only package inventory verification is stubbed. All params are read through Orbax.
    monkeypatch.setattr(_package, "verify_package", lambda path: _package.Manifest(path.name, {}))
    return root


def _check_backbone(actual, expected):
    flat = flatten_dict(actual)
    reference = flatten_dict(expected)
    assert flat.keys() == reference.keys()
    for path, value in reference.items():
        np.testing.assert_array_equal(np.asarray(flat[path], dtype=np.float32), value, err_msg=str(path))


@pytest.mark.parametrize("from_base", [True, False], ids=["optimist-base", "converted-ltx"])
def test_video_starts_with_all_teacher_weights_or_a_fresh_gripper_encoder(tmp_path, backbone, package, from_base):
    recipe = _tiny(_VIDEO, tmp_path)
    expected = dict(backbone)
    if from_base:
        config = _train.configure(recipe, package=package)
    else:
        # The original LTX weights predate Optimist's learned gripper conditioning.
        gripper = expected.pop("proprio_encoder")
        params = tmp_path / "params"
        _convert._check_against_joint_backbone(expected, recipe.model.backbone.load_metadata()["backbone_kwargs"])
        _convert._save_params(params, expected)
        config = _train.configure(recipe, ltx_params=str(params))
        expected["proprio_encoder"] = jax.tree.map(np.zeros_like, gripper)
    state = _init.init_train_state(config, jax.random.key(12), _sharding.make_mesh(1), resume=False).train_state
    assert int(state.step) == 0
    for params in (state.params, state.ema_params):
        tree = params.to_pure_dict()
        assert set(tree) == {"backbone"}
        _check_backbone(tree["backbone"], expected)
    trainable = state.params.filter(config.trainable_filter).to_pure_dict()["backbone"]
    assert "text_connector" not in trainable
    assert {"blocks", "proprio_encoder", "proj_out"} <= trainable.keys()


@pytest.mark.parametrize("from_base", [True, False], ids=["optimist-base", "user-video-ema"])
def test_distillation_initializes_student_heads_and_runtime_teacher_from_same_source(
    tmp_path, backbone, package, from_base
):
    recipe = _tiny(_STUDENT, tmp_path)
    if from_base:
        expected = backbone
        config = _train.configure(recipe, package=package)
        assert Path(config.model.pdd.negative_text_embeddings_path) == package / "uncond_ltx_negative.npy"
    else:
        expected = jax.tree.map(np.negative, backbone)
        step = tmp_path / "19999"
        _save(step, expected)
        config = _train.configure(recipe, video_step=str(step))
        assert config.model.pdd.negative_text_embeddings_path == recipe.model.pdd.negative_text_embeddings_path
    assert isinstance(config.weight_loader, _loaders.PddStudentWeightLoader)
    assert config.model.pdd.teacher_params_path == config.weight_loader.params_path
    mesh = _sharding.make_mesh(1)
    state = _init.init_train_state(config, jax.random.key(23), mesh, resume=False).train_state
    assert state.ema_params is None
    student = state.params.to_pure_dict()
    _check_backbone(student["backbone"], expected)
    for key, head in student["pdd_heads"].items():
        projection = expected["proj_out"][key]
        assert head.shape == (config.model.pdd.num_intervals, *projection.shape)
        np.testing.assert_array_equal(head, np.broadcast_to(projection, head.shape))
    # This second loader also runs on resume, when the student comes from its own checkpoint.
    _, teacher = _trainer._load_pdd_teacher_if_distilling(config, mesh)
    _check_backbone(teacher.to_pure_dict(), expected)
    assert teacher.to_pure_dict()["proj_out"]["kernel"].dtype == jnp.bfloat16


@pytest.mark.parametrize("name", [_VIDEO, _STUDENT])
def test_distilled_policy_cannot_replace_a_full_teacher(name, tmp_path, package):
    with pytest.raises(ValueError, match="Optimist"):
        _train.configure(_tiny(name, tmp_path), package=package.with_name("Optimist"))


def test_video_fine_tuning_rejects_missing_learned_gripper_weights(tmp_path, package, backbone):
    config = _train.configure(_tiny(_VIDEO, tmp_path), package=package)
    step = tmp_path / "incomplete" / "99999"
    _save(step, {key: value for key, value in backbone.items() if key != "proprio_encoder"})
    loader = dataclasses.replace(config.weight_loader, params_path=str(step / "params"))
    with pytest.raises(ValueError, match="proprio_encoder"):
        loader.load({"backbone": backbone})


@pytest.fixture
def region_checks(monkeypatch):
    checked = []
    monkeypatch.setattr(_utils, "validate_config_gcs_regions", checked.append)
    return checked


def test_cli_passes_trainer_overrides_and_validates_selected_teacher(tmp_path, region_checks):
    source = tmp_path / "video" / "19999"
    _save(source, {"proj_out": {"kernel": np.ones((2, 3), np.float32), "bias": np.ones(3, np.float32)}})
    output = tmp_path / "run"
    config = _train.parse_args(
        ["--video-step", str(source), _STUDENT, "--num-train-steps", "7", "--checkpoint-dir-override", str(output)]
    )
    assert len(region_checks) == 1
    assert region_checks[0] is config
    assert config.num_train_steps == 7
    assert str(config.checkpoint_dir) == str(output)
    assert config.weight_loader.params_path == config.model.pdd.teacher_params_path == str(source / "params")


@pytest.mark.usefixtures("region_checks")
def test_cli_rejects_a_distilled_checkpoint_as_its_own_teacher(tmp_path):
    step = tmp_path / "249"
    projection = {"kernel": np.ones((2, 3), np.float32), "bias": np.ones(3, np.float32)}
    _save(step, {"proj_out": projection}, pdd_heads=jax.tree.map(lambda x: np.stack([x, x]), projection))
    with mock.patch.object(_loaders.ocp, "PyTreeCheckpointer", side_effect=AssertionError("JAX is not ready")):
        config = _train.parse_args(["--video-step", str(step), _STUDENT])
    with (
        mock.patch.object(_trainer.training_utils, "require_writable_compilation_cache"),
        mock.patch.object(_sharding, "initialize_mesh", return_value=_sharding.make_mesh(1)) as initialize,
        pytest.raises(ValueError, match=r"undistilled|pdd_heads"),
    ):
        _trainer.main(config)
    initialize.assert_called_once()


@pytest.mark.usefixtures("region_checks")
@pytest.mark.parametrize("previous_run", [True, False])
def test_initial_recovery_checks_queue_before_logging_and_reinitializes_from_source(tmp_path, previous_run):
    if previous_run:
        (tmp_path / "wandb_id.txt").write_text("original")
    config = _train.parse_args(
        [
            "--ltx-params",
            "original-weights",
            _VIDEO,
            "--recover-initial",
            "--checkpoint-dir-override",
            str(tmp_path),
            "--num-train-steps",
            "1",
            "--seed",
            "37",
            "--wandb-enabled",
        ]
    )
    assert config.recover_initial
    assert not config.resume
    assert config.weight_loader.params_path == "original-weights"

    def open_queue(received, *, sharding, resume_step, resume_cursor):
        assert received is config
        assert resume_step is None
        assert resume_cursor is None
        logging.assert_not_called()
        return mock.Mock(dataset_size=None), None

    with (
        mock.patch.object(_trainer.training_utils, "require_writable_compilation_cache"),
        mock.patch.object(_sharding, "initialize_mesh", return_value=_sharding.make_mesh(1)),
        mock.patch.object(_trainer._checkpoints, "make_checkpoint_manager"),
        mock.patch.object(_trainer._logging, "init_wandb") as logging,
        mock.patch.object(_trainer._data_loader, "create_data_loader_for_training", side_effect=open_queue),
        mock.patch.object(_init, "init_train_state", side_effect=InterruptedError("initializing")) as initialize,
        pytest.raises(InterruptedError, match="initializing"),
    ):
        _trainer.main(config, strict_resume=True)
    assert logging.call_args.kwargs["resuming"] == previous_run
    assert initialize.call_args.args[0] is config
    assert not initialize.call_args.kwargs["resume"]
    _, expected = jax.random.split(jax.random.key(37))
    np.testing.assert_array_equal(jax.random.key_data(initialize.call_args.args[1]), jax.random.key_data(expected))


@pytest.mark.usefixtures("region_checks")
def test_initial_recovery_requires_original_source_arguments(tmp_path):
    with pytest.raises(ValueError, match="Supply a package or a video step"):
        _train.parse_args([_STUDENT, "--recover-initial"])
    config = _train.parse_args(["--video-step", str(tmp_path / "12"), _STUDENT, "--recover-initial"])
    assert config.model.pdd.teacher_params_path == config.weight_loader.params_path == str(tmp_path / "12/params")


@pytest.mark.usefixtures("region_checks")
def test_resume_cannot_silently_start_a_new_run(tmp_path):
    output = tmp_path / "typo"
    with pytest.warns(UserWarning, match="resume"):
        config = _train.parse_args(
            ["--ltx-params", "unused", _VIDEO, "--checkpoint-dir-override", str(output), "--resume"]
        )
    with (
        mock.patch.object(_trainer.training_utils, "require_writable_compilation_cache"),
        mock.patch.object(_sharding, "initialize_mesh", return_value=_sharding.make_mesh(1)),
        pytest.raises(ValueError, match="existing training checkpoint"),
    ):
        _trainer.main(config, strict_resume=True)


@pytest.mark.parametrize(
    "args",
    [
        ["--ltx-params", "weights", "--package", "model", _VIDEO],
        ["--video-step", "video/19999", "--package", "model", _STUDENT],
    ],
)
def test_cli_rejects_ambiguous_sources_before_accessing_assets(args, region_checks):
    with pytest.raises(ValueError, match=r"optimist_base_video|optimist_distill"):
        _train.parse_args(args)
    assert not region_checks


def test_cli_warns_when_resume_can_supersede_initial_weights(tmp_path, region_checks):
    params = tmp_path / "params"
    _convert._save_params(params, {"proj_out": {"bias": np.ones(2, np.float32)}})
    with pytest.warns(UserWarning, match="resume"):
        config = _train.parse_args(["--ltx-params", str(params), _VIDEO, "--resume"])
    assert config.resume
    assert config.weight_loader.params_path == str(params)
    assert region_checks[0] is config


@pytest.mark.usefixtures("region_checks")
def test_cli_cannot_overwrite_the_warm_start_source(tmp_path):
    params = tmp_path / "params"
    _convert._save_params(params, {"proj_out": {"bias": np.ones(2, np.float32)}})
    with pytest.raises(ValueError, match="overwrite"):
        _train.parse_args(
            ["--ltx-params", str(params), _VIDEO, "--checkpoint-dir-override", str(tmp_path), "--overwrite"]
        )
