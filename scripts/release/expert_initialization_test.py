"""Exercise the expert recipes with tiny, distinguishable Orbax parameters."""

from pathlib import Path
from types import SimpleNamespace

from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest

from optimist.training import checkpoint_markers as _markers
from optimist.training import init_state as _init
from optimist.training import sharding as _sharding
from optimist.training import weight_loaders as _loaders
from optimist.training.config.configs import ltx as _ltx
from scripts.release import model_package as _package
from scripts.release import train as _train

_BASE = _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME
_PDD = _ltx.LTX25_OWN_MOTION_PDD_NAME
_IQL = _ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME
pytestmark = pytest.mark.skipif(not _ltx.CONFIGS, reason="Expert recipes require MaxDiffusion")


def _array(value: int) -> np.ndarray:
    return np.full((2, 2), value, np.float32)


def _tree(recipe: str, trunk: int, offset: int) -> dict:
    """Each role has its own sentinel. Fresh targets copy online Q and restored targets differ."""
    backbone = {"proj_in": {"kernel": _array(trunk)}}
    tree = {"backbone": backbone}
    if recipe == _IQL:
        target = offset + (3 if offset else 1)
        backbone["mot_experts"] = {
            0: {"readout_tokens": _array(offset + 1)},
            1: {"readout_tokens": _array(offset + 2)},
        }
        backbone["mot_target_experts"] = {0: {"readout_tokens": _array(target)}}
        tree["value_function"] = {
            "head": {"linear": {"kernel": _array(offset + 4)}},
            "v_head": {"linear": {"kernel": _array(offset + 5)}},
            "target_q_readout_head": {"linear": {"kernel": _array(target + 3)}},
        }
    else:
        backbone["mot_experts"] = {0: {"velocity_heads": {0: {"kernel": _array(offset + 1)}}}}
        if recipe == _PDD:
            tree["pdd_heads"] = {
                "kernel": np.full((4, 2, 2), trunk + 1, np.float32),
                "bias": np.full((4, 2), trunk + 2, np.float32),
            }
    # Same-shaped submodules across action and Q expose accidental positional matches.
    backbone["mot_experts"][0]["layers"] = {0: {"kernel": _array(offset + 7)}}
    if recipe == _IQL:
        backbone["mot_target_experts"][0]["layers"] = {0: {"kernel": _array(target + 6)}}
    return tree


class _ExpertModel(nnx.Module):
    def __init__(self, recipe: str):
        # Only the network construction is replaced. The real recipe determines every filter and optimizer setting.
        for key, subtree in _tree(recipe, 0, 0).items():
            setattr(self, key, nnx.data(jax.tree.map(lambda x: nnx.Param(jnp.asarray(x)), subtree)))


def _save(step: Path, tree: dict, *, full_video: bool = True) -> Path:
    step.mkdir(parents=True)
    if full_video and "value_function" not in tree:
        tree["backbone"]["proj_out"] = {"kernel": _array(99), "bias": np.zeros(2, np.float32)}
    _markers.save_pose_convention(step / "assets")
    _markers.save_token_position_convention(step / "assets")
    wrapped = jax.tree.map(lambda x: {"value": x}, tree)
    with ocp.PyTreeCheckpointer() as writer:
        writer.save(step / "params", {"params": {"critic": {"params": wrapped}}})
    return step


def test_feature_only_action_step_cannot_replace_the_full_video_model(tmp_path):
    step = _save(tmp_path / "249", _tree(_PDD, 10, 20), full_video=False)
    loader = _loaders.ExpertWeightLoader(video_params_path=str(step / "params"), distilled=True)
    with pytest.raises(ValueError, match="proj_out"):
        loader.load(_tree(_PDD, 0, 0))


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    root = tmp_path_factory.mktemp("expert-weights")
    for name, recipe in (("Optimist-Base", _BASE), ("Optimist", _PDD)):
        policy = _tree(recipe, 10, 20)
        _save(root / name / "policy/99999", policy)
        video = _tree(recipe, 40, 0)
        del video["backbone"]["mot_experts"]
        _save(root / name / "video/249", video)
    _save(root / "Optimist/value/19999", _tree(_IQL, 70, 30))
    return root


def _config(recipe: str):
    return next(config for config in _ltx.CONFIGS if config.name == recipe)


@pytest.fixture(autouse=True)
def package_lookup(monkeypatch):
    # These fixtures contain only checkpoint steps. Package hashes and file layout have separate tests.
    monkeypatch.setattr(_package, "verify_package", lambda path: SimpleNamespace(model=path.name))


@pytest.mark.parametrize("recipe", [_BASE, _PDD, _IQL])
@pytest.mark.parametrize("source", ["package", "package-fresh", "new-video", "new-video-with-experts"])
def test_training_initializes_exactly_the_requested_weights(recipe, source, weights, monkeypatch):
    package = weights / ("Optimist-Base" if recipe == _BASE else "Optimist")
    own_video = source.startswith("new-video")
    fresh = source in {"package-fresh", "new-video"}
    config = _train.configure(
        _config(recipe),
        package=None if source == "new-video" else package,
        video_step=str(package / "video/249") if own_video else None,
        fresh_experts=fresh,
    )
    monkeypatch.setattr(type(config.model), "create", lambda self, rng: _ExpertModel(recipe))
    state = _init.init_train_state(config, jax.random.key(7), _sharding.make_mesh(1), resume=False).train_state
    expected = _tree(recipe, 40 if own_video else 10, 0 if fresh else (30 if recipe == _IQL else 20))
    actual = flatten_dict(state.params.to_pure_dict())
    assert actual.keys() == flatten_dict(expected).keys()
    trainable = set()
    for path, value in flatten_dict(expected).items():
        np.testing.assert_array_equal(actual[path], value, err_msg=str(path))
        frozen = path[:2] == ("backbone", "proj_in") or path[0] == "pdd_heads"
        target = path[1] in {"mot_target_experts", "target_q_readout_head"}
        if not (target or frozen):
            trainable.add(path)
        assert actual[path].dtype == (jnp.bfloat16 if frozen else jnp.float32)
    assert set(flatten_dict(state.params.filter(config.trainable_filter).to_pure_dict())) == trainable
    # Fine-tuning starts a fresh Adam state. Neither the video weights nor the Polyak targets receive moments.
    nodes = jax.tree.leaves(state.opt_state, is_leaf=lambda x: isinstance(x, optax.ScaleByAdamState))
    (adam,) = (x for x in nodes if isinstance(x, optax.ScaleByAdamState))
    assert int(state.step) == 0
    assert int(adam.count) == 0
    for moments in (adam.mu, adam.nu):
        leaves = flatten_dict(moments.to_pure_dict())
        assert set(leaves) == trainable
        for leaf in leaves.values():
            assert leaf.dtype == jnp.dtype(config.optimizer_state_dtype)
            np.testing.assert_array_equal(leaf, 0)


@pytest.mark.parametrize("recipe", [_BASE, _PDD, _IQL])
def test_recipe_rejects_wrong_package_and_ambiguous_sources(recipe, weights):
    config = _config(recipe)
    wrong_package = weights / ("Optimist" if recipe == _BASE else "Optimist-Base")
    with pytest.raises(ValueError, match=r"Optimist"):
        _train.configure(config, package=wrong_package)
    package = weights / ("Optimist-Base" if recipe == _BASE else "Optimist")
    video = str(package / "video/249")
    with pytest.raises(ValueError, match=r"fresh|package"):
        _train.configure(config, video_step=video)
    with pytest.raises(ValueError, match=r"fresh|package"):
        _train.configure(config, package=package, video_step=video, fresh_experts=True)


@pytest.mark.parametrize(
    ("recipe", "video", "experts"),
    [
        (_BASE, "Optimist/policy/99999", None),
        (_PDD, "Optimist-Base/policy/99999", None),
        (_IQL, "Optimist-Base/policy/99999", None),
        (_BASE, "Optimist/value/19999", None),
        (_IQL, "Optimist/policy/99999", "Optimist/policy/99999"),
        (_PDD, "Optimist/policy/99999", "Optimist/value/19999"),
    ],
)
def test_refuse_wrong_video_or_expert_role(recipe, video, experts, weights):
    loader = _loaders.ExpertWeightLoader(
        video_params_path=str(weights / video / "params"),
        distilled=recipe != _BASE,
        experts_params_path=str(weights / experts / "params") if experts else None,
    )
    with pytest.raises(ValueError, match=r"(?i)video|expert|pdd|value|action|target"):
        loader.load(_tree(recipe, 0, 0))


@pytest.mark.parametrize(
    ("recipe", "path"),
    [
        (_PDD, ("pdd_heads", "bias")),
        (_BASE, ("backbone", "mot_experts", 0, "velocity_heads", 0, "kernel")),
        (_IQL, ("backbone", "mot_experts", 1, "readout_tokens")),
        (_IQL, ("backbone", "mot_target_experts", 0, "readout_tokens")),
        (_IQL, ("value_function", "target_q_readout_head", "linear", "kernel")),
        (_IQL, ("value_function", "v_head", "linear", "kernel")),
        (_IQL, ("value_function", "head", "linear", "kernel")),
    ],
)
@pytest.mark.parametrize("defect", ["missing", "misshaped"])
def test_refuse_partial_or_misshaped_expert_restore(recipe, path, defect, tmp_path, weights):
    tree = _tree(recipe, 10, 20)
    parent = tree
    for part in path[:-1]:
        parent = parent[part]
    if defect == "missing":
        del parent[path[-1]]
    else:
        parent[path[-1]] = np.zeros((2, 3), np.float32)
    source = str(_save(tmp_path / "99", tree) / "params")
    loader = _loaders.ExpertWeightLoader(
        video_params_path=str(weights / "Optimist/policy/99999/params") if recipe == _IQL else source,
        distilled=recipe != _BASE,
        experts_params_path=source,
    )
    with pytest.raises(ValueError, match=r"(?i)missing|shape|restore|expert|head|match|pdd"):
        loader.load(_tree(recipe, 0, 0))


@pytest.mark.parametrize("defect", ["kernel", "bias", "unequal-grid"])
def test_iql_checks_distilled_video_before_skipping_its_heads(tmp_path, defect):
    video = _tree(_PDD, 10, 20)
    heads = video["pdd_heads"]
    if defect == "unequal-grid":
        heads["bias"] = heads["bias"][:-1]
    else:
        del heads[defect]
    path = str(_save(tmp_path / "249", video) / "params")
    loader = _loaders.ExpertWeightLoader(video_params_path=path, distilled=True)
    with pytest.raises(ValueError, match=r"(?i)pdd|head|distill"):
        loader.load(_tree(_IQL, 0, 0))


@pytest.mark.parametrize("marker", ["pose_convention.json", "token_position_convention.json"])
def test_expert_fine_tuning_requires_the_trained_conventions(tmp_path, marker):
    step = _save(tmp_path / "99999", _tree(_BASE, 10, 20))
    (step / "assets" / marker).unlink()
    path = str(step / "params")
    loader = _loaders.ExpertWeightLoader(video_params_path=path, distilled=False, experts_params_path=path)
    with pytest.raises(ValueError, match=r"(?i)pose|token|convention"):
        loader.load(_tree(_BASE, 0, 0))
