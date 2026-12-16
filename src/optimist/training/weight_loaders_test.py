"""Tests for joint video model weight-loader source-to-destination mappings."""

from typing import Any

import numpy as np
import pytest

import optimist.training.checkpoint_markers as _checkpoint_markers
import optimist.training.weight_loaders as weight_loaders
import optimist.video_prediction.joint.config as joint_config

_LOADED_MARKER = 1.0
_FRESH_MARKER = 0.0
_REQUIRE_TOKENS_AT_CURRENT_TOKEN_POSITIONS = weight_loaders._require_tokens_trained_under_current_token_positions


@pytest.fixture(autouse=True)
def _experts_at_current_token_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The checkpoints most tests name are not on disk, so their experts pass the token position check unless the test
    is about that check (`TestExpertsTokenPositionConvention`)."""
    monkeypatch.setattr(
        weight_loaders, "_require_tokens_trained_under_current_token_positions", lambda params_path: None
    )


def _filled(shape: tuple[int, ...], value: float) -> np.ndarray:
    return np.full(shape, value, dtype=np.float32)


def _mot_backbone_reference() -> dict[str, Any]:
    """Return a fresh MoT backbone tree without main-backbone action/readout modules."""
    return {
        "proj_in": {"kernel": _filled((2, 3), _FRESH_MARKER)},
        "blocks": {0: {"attn1": {"query": {"kernel": _filled((4, 4), _FRESH_MARKER)}}}},
        "mot_experts": {
            0: {
                "readout_tokens": _filled((1, 8), _FRESH_MARKER),
                "layers": {0: {"self_attn": {"query": {"kernel": _filled((8, 4), _FRESH_MARKER)}}}},
            }
        },
    }


def _mot_reference_params() -> dict[str, Any]:
    return {
        "backbone": _mot_backbone_reference(),
        "vae": {"decoder": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
        "value_function": {"head": {"kernel": _filled((8, 1), _FRESH_MARKER)}},
    }


def _source_backbone() -> dict[str, Any]:
    # String block keys mirror the orbax-restored form (`_normalize_key` must
    # match them against the reference's integer keys).
    return {
        "proj_in": {"kernel": _filled((2, 3), _LOADED_MARKER)},
        "blocks": {"0": {"attn1": {"query": {"kernel": _filled((4, 4), _LOADED_MARKER)}}}},
    }


def _expert_tree(marker: float, key: int | str) -> dict[str, Any]:
    """One expert laid out like `_mot_backbone_reference`'s, under `key` (orbax restores integer keys as strings)."""
    return {
        key: {
            "readout_tokens": _filled((1, 8), marker),
            "layers": {key: {"self_attn": {"query": {"kernel": _filled((8, 4), marker)}}}},
        }
    }


def _reference_with_target_experts() -> dict[str, Any]:
    """`_mot_reference_params` for an IQL model, whose online experts have Polyak targets under `backbone`."""
    params = _mot_reference_params()
    params["backbone"]["mot_target_experts"] = _expert_tree(_FRESH_MARKER, 0)
    return params


def _install_fake_restore(monkeypatch: pytest.MonkeyPatch, trees_by_path: dict[str, Any]) -> None:
    def fake_restore_params(path, restore_type=None, **kwargs):
        del restore_type, kwargs
        return trees_by_path[str(path)]

    monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
    monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)


class TestPretrainedVideoBackboneWeightLoader:
    def test_pretrained_weights_load_and_mot_experts_stay_fresh(self, monkeypatch):
        _install_fake_restore(
            monkeypatch,
            {
                "pretrained_backbone": _source_backbone(),
                "pretrained_vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
            },
        )
        loader = weight_loaders.PretrainedVideoBackboneWeightLoader(
            params_path="pretrained_backbone", vae_params_path="pretrained_vae"
        )
        result = loader.load(_mot_reference_params())

        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["blocks"][0]["attn1"]["query"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)
        np.testing.assert_array_equal(
            result["backbone"]["mot_experts"][0]["layers"][0]["self_attn"]["query"]["kernel"], _FRESH_MARKER
        )
        np.testing.assert_array_equal(result["vae"]["decoder"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["value_function"]["head"]["kernel"], _FRESH_MARKER)

    def test_module_rng_state_keeps_its_fresh_value(self, monkeypatch):
        _install_fake_restore(
            monkeypatch,
            {
                "pretrained_backbone": _source_backbone(),
                "pretrained_vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
            },
        )
        reference = _mot_reference_params()
        reference["vae"]["dropout"] = {"rngs": {"count": _filled((), _FRESH_MARKER)}}
        loader = weight_loaders.PretrainedVideoBackboneWeightLoader(
            params_path="pretrained_backbone", vae_params_path="pretrained_vae"
        )
        result = loader.load(reference)

        np.testing.assert_array_equal(result["vae"]["dropout"]["rngs"]["count"], _FRESH_MARKER)
        np.testing.assert_array_equal(result["vae"]["decoder"]["kernel"], _LOADED_MARKER)


class TestJointCheckpointWarmStartWeightLoader:
    def test_destination_only_restore_requests_only_destination_backbone_and_vae(self, monkeypatch):
        source = {
            "critic": {
                "params": {
                    "backbone": _source_backbone(),
                    "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                    "value_function": {"head": {"kernel": _filled((8, 1), _LOADED_MARKER)}},
                }
            }
        }
        recorded_references = []

        def fake_restore_params(path, restore_type=None, restore_reference=None, **kwargs):
            del path, restore_type, kwargs
            recorded_references.append(restore_reference)
            return source

        monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path="pre_mot_ckpt", restore_destination_only=True
        )
        loader.load(_mot_reference_params())

        assert len(recorded_references) == 1
        critic_reference = recorded_references[0]["critic"]["params"]
        assert set(critic_reference) == {"backbone", "vae"}
        assert "value_function" not in critic_reference

    def test_pre_mot_checkpoint_into_mot_destination(self, monkeypatch):
        """A pre-MoT checkpoint warms shared backbone weights but not MoT expert parameters."""
        pre_mot_source_backbone = {
            **_source_backbone(),
            "action_token_embed": {"fc1": {"kernel": _filled((7, 16), _LOADED_MARKER)}},
            "readout_token": _filled((1, 64), _LOADED_MARKER),
        }
        _install_fake_restore(
            monkeypatch,
            {
                "pre_mot_ckpt": {
                    "critic": {
                        "params": {
                            "backbone": pre_mot_source_backbone,
                            "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                            # Pre-MoT head reads inner_dim=64; the MoT destination head reads
                            # the expert hidden_dim (8 here) — deliberate shape mismatch.
                            "value_function": {"head": {"kernel": _filled((64, 1), _LOADED_MARKER)}},
                        }
                    }
                }
            },
        )
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="pre_mot_ckpt")
        result = loader.load(_mot_reference_params())

        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["blocks"][0]["attn1"]["query"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)
        # The merge is reference-key-driven: pre-MoT value params with no
        # destination are dropped, not grafted in.
        assert "action_token_embed" not in result["backbone"]
        assert "readout_token" not in result["backbone"]
        np.testing.assert_array_equal(result["vae"]["decoder"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["value_function"]["head"]["kernel"], _FRESH_MARKER)

    def test_rejects_malformed_source_tree(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"bad_ckpt": {"policy": {"params": {}}}})
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="bad_ckpt")
        with pytest.raises(ValueError, match="critic/params"):
            loader.load(_mot_reference_params())

    def test_vae_less_destination_warm_starts_without_a_vae(self, monkeypatch):
        """A latent-queue video checkpoint, which has no VAE, warms a latent-queue expert trainer."""
        _install_fake_restore(
            monkeypatch,
            {"latent_queue_ckpt": {"critic": {"params": {"backbone": _source_backbone()}}}},
        )
        reference = _mot_reference_params()
        del reference["vae"]
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path="latent_queue_ckpt", restore_destination_only=True
        )
        result = loader.load(reference)

        assert "vae" not in result
        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)

    def test_source_without_value_function_cold_inits_head(self, monkeypatch):
        """A pure-video source leaves the destination value head freshly initialized."""
        _install_fake_restore(
            monkeypatch,
            {
                "video_ckpt": {
                    "critic": {
                        "params": {
                            "backbone": _source_backbone(),
                            "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                        }
                    }
                }
            },
        )
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="video_ckpt")
        result = loader.load(_mot_reference_params())
        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["value_function"]["head"]["kernel"], _FRESH_MARKER)


def _pdd_heads(marker: float, *, num_intervals: int = 4) -> dict[str, Any]:
    return {"kernel": _filled((num_intervals, 3, 2), marker), "bias": _filled((num_intervals, 2), marker)}


def _pdd_destination() -> dict[str, Any]:
    """The params of a MoT model that carries PDD heads: no VAE, value function or Polyak targets."""
    return {"backbone": _mot_backbone_reference(), "pdd_heads": _pdd_heads(_FRESH_MARKER)}


def _pdd_student_checkpoint(heads: dict[str, Any] | None) -> dict[str, Any]:
    """A PDD student's video-only checkpoint (the trunk and its heads), or the trunk alone when `heads` is None."""
    params: dict[str, Any] = {"backbone": _source_backbone()}
    if heads is not None:
        params["pdd_heads"] = heads
    return {"critic": {"params": params}}


class TestJointCheckpointWarmStartWeightLoaderPddHeads:
    """A model that carries distilled PDD heads beside MoT experts takes the trunk and the heads from a PDD student's
    video-only checkpoint, and starts its experts fresh."""

    @pytest.mark.parametrize("restore_destination_only", [True, False])
    def test_the_heads_and_trunk_are_restored_and_the_experts_stay_fresh(
        self, monkeypatch, tmp_path, restore_destination_only
    ):
        recorded_references = []

        def fake_restore_params(path, restore_type=None, restore_reference=None, **kwargs):
            del path, restore_type, kwargs
            recorded_references.append(restore_reference)
            return _pdd_student_checkpoint(_pdd_heads(_LOADED_MARKER))

        monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
        monkeypatch.setattr(
            weight_loaders,
            "_require_tokens_trained_under_current_token_positions",
            _REQUIRE_TOKENS_AT_CURRENT_TOKEN_POSITIONS,
        )
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path=str(tmp_path / "student" / "params"), restore_destination_only=restore_destination_only
        )

        result = loader.load(_pdd_destination())

        if restore_destination_only:
            assert set(recorded_references[0]["critic"]["params"]) == {"backbone", "pdd_heads"}
        else:
            assert recorded_references == [None]
        assert set(result) == {"backbone", "pdd_heads"}
        np.testing.assert_array_equal(result["pdd_heads"]["kernel"], _pdd_heads(_LOADED_MARKER)["kernel"])
        np.testing.assert_array_equal(result["pdd_heads"]["bias"], _pdd_heads(_LOADED_MARKER)["bias"])
        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)
        np.testing.assert_array_equal(
            result["backbone"]["mot_experts"][0]["layers"][0]["self_attn"]["query"]["kernel"], _FRESH_MARKER
        )

    def test_a_destination_without_heads_requests_and_takes_none(self, monkeypatch):
        recorded_references = []

        def fake_restore_params(path, restore_type=None, restore_reference=None, **kwargs):
            del path, restore_type, kwargs
            recorded_references.append(restore_reference)
            return _pdd_student_checkpoint(_pdd_heads(_LOADED_MARKER))

        monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path="student", restore_destination_only=True
        )

        result = loader.load({"backbone": _mot_backbone_reference()})

        assert set(recorded_references[0]["critic"]["params"]) == {"backbone"}
        assert set(result) == {"backbone"}

    def test_a_source_without_heads_is_refused_so_that_they_never_start_at_zeros(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"video_ckpt": _pdd_student_checkpoint(None)})
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path="video_ckpt", restore_destination_only=True
        )

        with pytest.raises(ValueError, match="holds none"):
            loader.load(_pdd_destination())

    def test_heads_of_another_shape_are_refused(self, monkeypatch):
        mismatched_heads = _pdd_heads(_LOADED_MARKER, num_intervals=3)
        _install_fake_restore(monkeypatch, {"student": _pdd_student_checkpoint(mismatched_heads)})
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(
            params_path="student", restore_destination_only=True
        )

        with pytest.raises(ValueError, match="different shape"):
            loader.load(_pdd_destination())


def _pdd_student_destination(*, num_intervals: int = 4) -> dict[str, Any]:
    """The params of a video-only PDD student: a trunk with an output projection and one head per interval."""
    return {
        "backbone": {
            "proj_in": {"kernel": _filled((2, 3), _FRESH_MARKER)},
            "blocks": {0: {"attn1": {"query": {"kernel": _filled((4, 4), _FRESH_MARKER)}}}},
            "norm_out": {"scale": None},
            "proj_out": {"kernel": _filled((3, 2), _FRESH_MARKER), "bias": _filled((2,), _FRESH_MARKER)},
        },
        "pdd_heads": _pdd_heads(_FRESH_MARKER, num_intervals=num_intervals),
    }


def _pdd_teacher_checkpoint() -> dict[str, Any]:
    backbone = {
        "proj_in": {"kernel": _filled((2, 3), _LOADED_MARKER)},
        "blocks": {"0": {"attn1": {"query": {"kernel": _filled((4, 4), _LOADED_MARKER)}}}},
        "proj_out": {"kernel": _filled((3, 2), _LOADED_MARKER), "bias": _filled((2,), _LOADED_MARKER)},
    }
    return {"critic": {"params": {"backbone": backbone}}}


class TestPddStudentWeightLoader:
    def test_the_backbone_is_the_teachers_and_every_head_is_a_copy_of_its_output_projection(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"teacher": _pdd_teacher_checkpoint()})

        result = weight_loaders.PddStudentWeightLoader(params_path="teacher").load(_pdd_student_destination())

        np.testing.assert_array_equal(result["backbone"]["blocks"][0]["attn1"]["query"]["kernel"], _LOADED_MARKER)
        assert result["pdd_heads"]["kernel"].shape == (4, 3, 2)
        np.testing.assert_array_equal(result["pdd_heads"]["kernel"], np.broadcast_to(_LOADED_MARKER, (4, 3, 2)))
        np.testing.assert_array_equal(result["pdd_heads"]["bias"], np.broadcast_to(_LOADED_MARKER, (4, 2)))

    def test_a_backbone_leaf_the_teacher_lacks_is_refused_instead_of_staying_at_its_initialization(self, monkeypatch):
        teacher = _pdd_teacher_checkpoint()
        del teacher["critic"]["params"]["backbone"]["blocks"]
        _install_fake_restore(monkeypatch, {"teacher": teacher})

        with pytest.raises(ValueError, match=r"PddStudentWeightLoader would leave model parameters unrestored.*blocks"):
            weight_loaders.PddStudentWeightLoader(params_path="teacher").load(_pdd_student_destination())

    def test_a_backbone_leaf_with_another_shape_is_refused(self, monkeypatch):
        teacher = _pdd_teacher_checkpoint()
        teacher["critic"]["params"]["backbone"]["proj_in"]["kernel"] = _filled((2, 5), _LOADED_MARKER)
        _install_fake_restore(monkeypatch, {"teacher": teacher})

        with pytest.raises(ValueError, match=r"different shape.*proj_in"):
            weight_loaders.PddStudentWeightLoader(params_path="teacher").load(_pdd_student_destination())

    def test_a_teacher_leaf_without_an_array_does_not_restore_the_array_parameter_it_stands_for(self, monkeypatch):
        teacher = _pdd_teacher_checkpoint()
        teacher["critic"]["params"]["backbone"]["blocks"]["0"]["attn1"]["query"]["kernel"] = None
        _install_fake_restore(monkeypatch, {"teacher": teacher})

        with pytest.raises(ValueError, match=r"missing from the checkpoints.*query"):
            weight_loaders.PddStudentWeightLoader(params_path="teacher").load(_pdd_student_destination())

    def test_a_destination_without_heads_is_refused(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"teacher": _pdd_teacher_checkpoint()})
        destination = _pdd_student_destination()
        del destination["pdd_heads"]

        with pytest.raises(ValueError, match="needs a destination with PDD heads"):
            weight_loaders.PddStudentWeightLoader(params_path="teacher").load(destination)


class TestVideoModelAndExpertsWarmStartWeightLoader:
    def _sources(self) -> dict[str, Any]:
        # The experts' run built a truncated backbone without the video model's later blocks and kept a value expert
        # (index 1) the destination drops; the video model has no experts.
        experts_backbone = {
            "proj_in": {"kernel": _filled((2, 3), 7.0)},
            "mot_experts": {
                "0": {
                    "readout_tokens": _filled((1, 8), _LOADED_MARKER),
                    "layers": {"0": {"self_attn": {"query": {"kernel": _filled((8, 4), _LOADED_MARKER)}}}},
                },
                "1": {"readout_tokens": _filled((1, 8), 9.0)},
            },
        }
        return {
            "video_ckpt": {"critic": {"params": {"backbone": _source_backbone()}}},
            "experts_ckpt": {"critic": {"params": {"backbone": experts_backbone}}},
        }

    def _reference(self) -> dict[str, Any]:
        return {"backbone": _mot_backbone_reference()}

    def _loader(self) -> weight_loaders.VideoModelAndExpertsWarmStartWeightLoader:
        return weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
            video_params_path="video_ckpt", experts_params_path="experts_ckpt"
        )

    def test_video_weights_from_the_video_model_and_experts_from_the_experts_run(self, monkeypatch):
        _install_fake_restore(monkeypatch, self._sources())
        loader = self._loader()
        result = loader.load(self._reference())

        backbone = result["backbone"]
        np.testing.assert_array_equal(backbone["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(backbone["blocks"][0]["attn1"]["query"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(backbone["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)
        np.testing.assert_array_equal(
            backbone["mot_experts"][0]["layers"][0]["self_attn"]["query"]["kernel"], _LOADED_MARKER
        )
        assert set(backbone["mot_experts"]) == {0}

    def test_each_source_is_asked_only_for_its_part(self, monkeypatch):
        sources = self._sources()
        requested = {}

        def fake_restore_params(path, restore_type=None, restore_reference=None, **kwargs):
            del restore_type, kwargs
            requested[str(path)] = restore_reference["critic"]["params"]["backbone"]
            return sources[str(path)]

        monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
        self._loader().load(self._reference())

        assert "mot_experts" not in requested["video_ckpt"]
        assert set(requested["experts_ckpt"]) == {"mot_experts"}

    def test_rejects_a_destination_leaf_no_source_holds(self, monkeypatch):
        sources = self._sources()
        del sources["video_ckpt"]["critic"]["params"]["backbone"]["blocks"]
        _install_fake_restore(monkeypatch, sources)
        loader = self._loader()
        with pytest.raises(ValueError, match="backbone/blocks/0/attn1/query/kernel"):
            loader.load(self._reference())

    def test_rejects_a_shape_mismatch(self, monkeypatch):
        sources = self._sources()
        sources["experts_ckpt"]["critic"]["params"]["backbone"]["mot_experts"]["0"]["readout_tokens"] = _filled(
            (1, 16), _LOADED_MARKER
        )
        _install_fake_restore(monkeypatch, sources)
        loader = self._loader()
        with pytest.raises(ValueError, match="readout_tokens has shape"):
            loader.load(self._reference())

    def test_fresh_expert_params_keep_their_initialization_and_are_not_read(self, monkeypatch):
        sources = self._sources()
        # The experts' run holds the parameter in another shape (another action width), which must not be read.
        sources["experts_ckpt"]["critic"]["params"]["backbone"]["mot_experts"]["0"]["readout_tokens"] = _filled(
            (1, 16), _LOADED_MARKER
        )
        _install_fake_restore(monkeypatch, sources)
        loader = weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
            video_params_path="video_ckpt",
            experts_params_path="experts_ckpt",
            fresh_expert_param_patterns=(r"backbone/mot_experts/.*/readout_tokens",),
        )
        result = loader.load(self._reference())

        expert = result["backbone"]["mot_experts"][0]
        np.testing.assert_array_equal(expert["readout_tokens"], _FRESH_MARKER)
        np.testing.assert_array_equal(expert["layers"][0]["self_attn"]["query"]["kernel"], _LOADED_MARKER)

    def test_fresh_expert_params_must_match_an_expert_parameter(self, monkeypatch):
        _install_fake_restore(monkeypatch, self._sources())
        loader = weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
            video_params_path="video_ckpt",
            experts_params_path="experts_ckpt",
            fresh_expert_param_patterns=(r"backbone/mot_experts/.*/missing",),
        )
        with pytest.raises(ValueError, match="match no expert parameter"):
            loader.load(self._reference())

    def _sources_with_pdd_heads(self) -> dict[str, Any]:
        """The sources of a PDD student's trunk and heads (the video model) and of experts that trained beside other
        heads, frozen: both checkpoints hold heads."""
        sources = self._sources()
        sources["video_ckpt"]["critic"]["params"]["pdd_heads"] = {
            "kernel": _filled((4, 8, 2), 4.0),
            "bias": _filled((4, 2), 4.0),
        }
        sources["experts_ckpt"]["critic"]["params"]["pdd_heads"] = {
            "kernel": _filled((4, 8, 2), 9.0),
            "bias": _filled((4, 2), 9.0),
        }
        return sources

    def _reference_with_pdd_heads(self) -> dict[str, Any]:
        return {
            **self._reference(),
            "pdd_heads": {"kernel": _filled((4, 8, 2), _FRESH_MARKER), "bias": _filled((4, 2), _FRESH_MARKER)},
        }

    def test_pdd_heads_come_from_the_video_model_with_its_trunk(self, monkeypatch):
        sources = self._sources_with_pdd_heads()
        requested = {}

        def fake_restore_params(path, restore_type=None, restore_reference=None, **kwargs):
            del restore_type, kwargs
            requested[str(path)] = restore_reference["critic"]["params"]
            return sources[str(path)]

        monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
        result = self._loader().load(self._reference_with_pdd_heads())

        np.testing.assert_array_equal(result["pdd_heads"]["kernel"], 4.0)
        np.testing.assert_array_equal(result["pdd_heads"]["bias"], 4.0)
        np.testing.assert_array_equal(result["backbone"]["blocks"][0]["attn1"]["query"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)
        assert set(requested["video_ckpt"]) == {"backbone", "pdd_heads"}
        assert set(requested["experts_ckpt"]) == {"backbone"}

    def test_rejects_pdd_heads_the_video_model_does_not_hold(self, monkeypatch):
        sources = self._sources_with_pdd_heads()
        del sources["video_ckpt"]["critic"]["params"]["pdd_heads"]
        _install_fake_restore(monkeypatch, sources)

        with pytest.raises(ValueError, match="video model's checkpoint video_ckpt holds none"):
            self._loader().load(self._reference_with_pdd_heads())

    def test_rejects_pdd_heads_of_another_shape(self, monkeypatch):
        sources = self._sources_with_pdd_heads()
        sources["video_ckpt"]["critic"]["params"]["pdd_heads"]["kernel"] = _filled((8, 8, 2), 4.0)
        _install_fake_restore(monkeypatch, sources)

        with pytest.raises(ValueError, match="pdd_heads/kernel has shape"):
            self._loader().load(self._reference_with_pdd_heads())

    def _reference_with_targets(self) -> dict[str, Any]:
        reference = self._reference()
        reference["backbone"]["mot_target_experts"] = _expert_tree(_FRESH_MARKER, 0)
        return reference

    def test_polyak_target_experts_come_from_the_experts_run(self, monkeypatch):
        sources = self._sources()
        sources["experts_ckpt"]["critic"]["params"]["backbone"]["mot_target_experts"] = _expert_tree(5.0, "0")
        requested = {}

        def fake_restore_params(path, restore_type=None, restore_reference=None, **kwargs):
            del restore_type, kwargs
            requested[str(path)] = restore_reference["critic"]["params"]["backbone"]
            return sources[str(path)]

        monkeypatch.setattr(weight_loaders._model, "restore_params", fake_restore_params)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)
        result = self._loader().load(self._reference_with_targets())

        backbone = result["backbone"]
        np.testing.assert_array_equal(backbone["mot_target_experts"][0]["readout_tokens"], 5.0)
        np.testing.assert_array_equal(
            backbone["mot_target_experts"][0]["layers"][0]["self_attn"]["query"]["kernel"], 5.0
        )
        np.testing.assert_array_equal(backbone["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)
        assert "mot_target_experts" not in requested["video_ckpt"]
        assert set(requested["experts_ckpt"]) == {"mot_experts", "mot_target_experts"}

    def test_rejects_target_experts_the_experts_run_does_not_hold(self, monkeypatch):
        _install_fake_restore(monkeypatch, self._sources())
        with pytest.raises(ValueError, match="holds no Polyak target experts"):
            self._loader().load(self._reference_with_targets())

    def test_rejects_a_target_expert_shape_mismatch(self, monkeypatch):
        sources = self._sources()
        experts_backbone = sources["experts_ckpt"]["critic"]["params"]["backbone"]
        experts_backbone["mot_target_experts"] = _expert_tree(5.0, "0")
        experts_backbone["mot_target_experts"]["0"]["readout_tokens"] = _filled((1, 16), 5.0)
        _install_fake_restore(monkeypatch, sources)
        with pytest.raises(ValueError, match="mot_target_experts/0/readout_tokens has shape"):
            self._loader().load(self._reference_with_targets())


class TestLoadFrozenVaeParams:
    """The frozen VAE asset is the validation source of truth, not the checkpoint's copy."""

    @staticmethod
    def _asset() -> dict[str, Any]:
        return {
            "encoder": {"conv_in": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
            "decoder": {"conv_out": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
        }

    def _patch_restore(self, monkeypatch, asset: dict[str, Any]) -> None:
        monkeypatch.setattr(weight_loaders._model, "restore_params", lambda *args, **kwargs: asset)
        monkeypatch.setattr(weight_loaders.download, "maybe_download", lambda path: path)

    def test_encoder_only_model_leaves_the_asset_decoder_unread(self, monkeypatch):
        """A model built with `vae_include_decoder=False` has no home for the decoder half."""
        self._patch_restore(monkeypatch, self._asset())

        loaded = weight_loaders.load_frozen_vae_params(
            "vae_asset",
            {"encoder": {"conv_in": {"kernel": _filled((3, 3), _FRESH_MARKER)}}},
        )

        assert set(loaded) == {"encoder"}
        np.testing.assert_array_equal(loaded["encoder"]["conv_in"]["kernel"], _filled((3, 3), _LOADED_MARKER))

    def test_decoding_model_gets_both_halves(self, monkeypatch):
        self._patch_restore(monkeypatch, self._asset())

        loaded = weight_loaders.load_frozen_vae_params(
            "vae_asset",
            {
                "encoder": {"conv_in": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
                "decoder": {"conv_out": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
            },
        )

        assert set(loaded) == {"encoder", "decoder"}

    def test_asset_missing_a_declared_subtree_fails_loudly(self, monkeypatch):
        """Silently leaving a declared param uninitialized would validate a randomly-weighted VAE."""
        self._patch_restore(
            monkeypatch,
            {
                "encoder": {"conv_in": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                "decoder": {"conv_in": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
            },
        )

        with pytest.raises(ValueError, match="decoder/conv_out"):
            weight_loaders.load_frozen_vae_params(
                "vae_asset",
                {
                    "encoder": {"conv_in": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
                    "decoder": {"conv_out": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
                },
            )

    def test_integer_block_keys_match_their_stringified_checkpoint_form(self, monkeypatch):
        """A params tree indexes blocks by int; orbax hands the same tree back with string keys."""
        self._patch_restore(
            monkeypatch,
            {"encoder": {"down_blocks": {"0": {"kernel": _filled((3, 3), _LOADED_MARKER)}}}},
        )

        loaded = weight_loaders.load_frozen_vae_params(
            "vae_asset",
            {"encoder": {"down_blocks": {0: {"kernel": _filled((3, 3), _FRESH_MARKER)}}}},
        )

        # Keyed the way the reference is, so it drops into an nnx.State of that shape.
        assert set(loaded["encoder"]["down_blocks"]) == {0}
        np.testing.assert_array_equal(loaded["encoder"]["down_blocks"][0]["kernel"], _filled((3, 3), _LOADED_MARKER))

    def test_missing_nested_entry_names_its_full_path(self, monkeypatch):
        """The path is built from mixed int/str components, which naive joining cannot format."""
        self._patch_restore(monkeypatch, {"encoder": {"down_blocks": {0: {}}}})

        with pytest.raises(ValueError, match="encoder/down_blocks/0/kernel"):
            weight_loaders.load_frozen_vae_params(
                "vae_asset",
                {"encoder": {"down_blocks": {0: {"kernel": _filled((3, 3), _FRESH_MARKER)}}}},
            )


class TestExpertsTokenPositionConvention:
    """Tokens the token position convention places (experts, candidate-action and readout modules, a value function)
    are copied only from a checkpoint whose assets record the convention this code
    implements, since they load into the same shapes under any other and would read other positions. A backbone
    without them is copied from any checkpoint: the video, observation and text positions did not change."""

    @staticmethod
    def _checkpoint(tmp_path, name: str, recorded: str | None) -> str:
        """The `params` path of a step directory whose assets record `recorded`, or nothing when it is None."""
        step_dir = tmp_path / name
        (step_dir / "params").mkdir(parents=True)
        if recorded is not None:
            _checkpoint_markers.save_token_position_convention(step_dir / "assets", recorded)
        return str(step_dir / "params")

    @staticmethod
    def _check_the_record(monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            weight_loaders,
            "_require_tokens_trained_under_current_token_positions",
            _REQUIRE_TOKENS_AT_CURRENT_TOKEN_POSITIONS,
        )

    @staticmethod
    def _experts_source() -> dict[str, Any]:
        experts = {
            "0": {
                "readout_tokens": _filled((1, 8), _LOADED_MARKER),
                "layers": {"0": {"self_attn": {"query": {"kernel": _filled((8, 4), _LOADED_MARKER)}}}},
            }
        }
        return {
            "critic": {
                "params": {
                    "backbone": {**_source_backbone(), "mot_experts": experts},
                    "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                    "value_function": {"head": {"kernel": _filled((8, 1), _LOADED_MARKER)}},
                }
            }
        }

    @staticmethod
    def _video_only_source() -> dict[str, Any]:
        return {
            "critic": {
                "params": {
                    "backbone": _source_backbone(),
                    "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                }
            }
        }

    _UNACCEPTABLE_RECORDS = (None, joint_config.LEGACY_TOKEN_POSITION_CONVENTION)

    @pytest.mark.parametrize("recorded", _UNACCEPTABLE_RECORDS)
    def test_video_and_experts_warm_start_refuses_experts_of_another_convention(self, monkeypatch, tmp_path, recorded):
        video = self._checkpoint(tmp_path, "video", None)
        experts = self._checkpoint(tmp_path, "experts", recorded)
        sources = TestVideoModelAndExpertsWarmStartWeightLoader()._sources()
        _install_fake_restore(monkeypatch, {video: sources["video_ckpt"], experts: sources["experts_ckpt"]})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
            video_params_path=video, experts_params_path=experts
        )
        with pytest.raises(ValueError, match="token position convention"):
            loader.load({"backbone": _mot_backbone_reference()})

    def test_video_and_experts_warm_start_accepts_experts_of_the_current_convention(self, monkeypatch, tmp_path):
        video = self._checkpoint(tmp_path, "video", None)
        experts = self._checkpoint(tmp_path, "experts", joint_config.TOKEN_POSITION_CONVENTION)
        sources = TestVideoModelAndExpertsWarmStartWeightLoader()._sources()
        _install_fake_restore(monkeypatch, {video: sources["video_ckpt"], experts: sources["experts_ckpt"]})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
            video_params_path=video, experts_params_path=experts
        )

        result = loader.load({"backbone": _mot_backbone_reference()})

        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)

    @pytest.mark.parametrize("recorded", _UNACCEPTABLE_RECORDS)
    def test_checkpoint_warm_start_refuses_copied_experts_of_another_convention(self, monkeypatch, tmp_path, recorded):
        source = self._checkpoint(tmp_path, "source", recorded)
        _install_fake_restore(monkeypatch, {source: self._experts_source()})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)
        with pytest.raises(ValueError, match="token position convention"):
            loader.load(_mot_reference_params())

    def test_checkpoint_warm_start_copies_experts_of_the_current_convention(self, monkeypatch, tmp_path):
        source = self._checkpoint(tmp_path, "source", joint_config.TOKEN_POSITION_CONVENTION)
        _install_fake_restore(monkeypatch, {source: self._experts_source()})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        result = loader.load(_mot_reference_params())

        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)

    def test_checkpoint_warm_start_from_a_video_model_without_a_record_loads(self, monkeypatch, tmp_path):
        """A video-only run trained before the record existed has no experts to copy, so it warm-starts experts."""
        source = self._checkpoint(tmp_path, "video_only", None)
        _install_fake_restore(monkeypatch, {source: self._video_only_source()})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        result = loader.load(_mot_reference_params())

        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)

    @staticmethod
    def _target_experts_only_source() -> dict[str, Any]:
        """A source whose only copied tokens placed by the convention are Polyak target experts."""
        return {
            "critic": {
                "params": {
                    "backbone": {**_source_backbone(), "mot_target_experts": _expert_tree(_LOADED_MARKER, "0")},
                    "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}},
                }
            }
        }

    @pytest.mark.parametrize("recorded", _UNACCEPTABLE_RECORDS)
    def test_checkpoint_warm_start_refuses_copied_target_experts_of_another_convention(
        self, monkeypatch, tmp_path, recorded
    ):
        source = self._checkpoint(tmp_path, "source", recorded)
        _install_fake_restore(monkeypatch, {source: self._target_experts_only_source()})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        with pytest.raises(ValueError, match="token position convention"):
            loader.load(_reference_with_target_experts())

    def test_checkpoint_warm_start_copies_target_experts_of_the_current_convention(self, monkeypatch, tmp_path):
        source = self._checkpoint(tmp_path, "source", joint_config.TOKEN_POSITION_CONVENTION)
        _install_fake_restore(monkeypatch, {source: self._target_experts_only_source()})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        result = loader.load(_reference_with_target_experts())

        np.testing.assert_array_equal(result["backbone"]["mot_target_experts"][0]["readout_tokens"], _LOADED_MARKER)

    @staticmethod
    def _candidate_action_modules(marker: float) -> dict[str, Any]:
        return {
            "action_token_embed": {"kernel": _filled((2, 8), marker)},
            "readout_token": _filled((1, 8), marker),
            "readout_norm": {"scale": _filled((8,), marker)},
        }

    @classmethod
    def _single_backbone_reference_params(cls) -> dict[str, Any]:
        """A destination whose single backbone reads candidate actions through a value readout, with no experts."""

        def backbone() -> dict[str, Any]:
            return {
                "proj_in": {"kernel": _filled((2, 3), _FRESH_MARKER)},
                "blocks": {0: {"attn1": {"query": {"kernel": _filled((4, 4), _FRESH_MARKER)}}}},
                **cls._candidate_action_modules(_FRESH_MARKER),
            }

        return {
            "backbone": backbone(),
            "vae": {"decoder": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
            "value_function": {"head": {"kernel": _filled((8, 1), _FRESH_MARKER)}},
        }

    @classmethod
    def _single_backbone_source(cls, *, candidate_modules: bool, value_function: bool) -> dict[str, Any]:
        backbone = _source_backbone()
        if candidate_modules:
            backbone.update(cls._candidate_action_modules(_LOADED_MARKER))
        params = {"backbone": backbone, "vae": {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}}}
        if value_function:
            params["value_function"] = {"head": {"kernel": _filled((8, 1), _LOADED_MARKER)}}
        return {"critic": {"params": params}}

    @pytest.mark.parametrize("recorded", _UNACCEPTABLE_RECORDS)
    def test_checkpoint_warm_start_refuses_copied_candidate_action_modules_of_another_convention(
        self, monkeypatch, tmp_path, recorded
    ):
        source = self._checkpoint(tmp_path, "source", recorded)
        _install_fake_restore(
            monkeypatch, {source: self._single_backbone_source(candidate_modules=True, value_function=False)}
        )
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        with pytest.raises(ValueError, match="token position convention"):
            loader.load(self._single_backbone_reference_params())

    def test_checkpoint_warm_start_copies_candidate_action_modules_of_the_current_convention(
        self, monkeypatch, tmp_path
    ):
        source = self._checkpoint(tmp_path, "source", joint_config.TOKEN_POSITION_CONVENTION)
        _install_fake_restore(
            monkeypatch, {source: self._single_backbone_source(candidate_modules=True, value_function=True)}
        )
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        result = loader.load(self._single_backbone_reference_params())

        np.testing.assert_array_equal(result["backbone"]["action_token_embed"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["readout_token"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["value_function"]["head"]["kernel"], _LOADED_MARKER)

    @pytest.mark.parametrize("recorded", _UNACCEPTABLE_RECORDS)
    def test_checkpoint_warm_start_refuses_a_copied_value_function_of_another_convention(
        self, monkeypatch, tmp_path, recorded
    ):
        source = self._checkpoint(tmp_path, "source", recorded)
        _install_fake_restore(
            monkeypatch, {source: self._single_backbone_source(candidate_modules=False, value_function=True)}
        )
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        with pytest.raises(ValueError, match="token position convention"):
            loader.load(self._single_backbone_reference_params())

    def test_checkpoint_warm_start_of_a_leaf_with_another_shape_reads_no_position_and_needs_no_record(
        self, monkeypatch, tmp_path
    ):
        source = self._checkpoint(tmp_path, "source", None)
        mismatched = self._single_backbone_source(candidate_modules=True, value_function=True)
        params = mismatched["critic"]["params"]
        params["backbone"]["action_token_embed"] = {"kernel": _filled((2, 5), _LOADED_MARKER)}
        params["backbone"]["readout_token"] = _filled((1, 5), _LOADED_MARKER)
        params["backbone"]["readout_norm"] = {"scale": _filled((5,), _LOADED_MARKER)}
        params["value_function"] = {"head": {"kernel": _filled((5, 1), _LOADED_MARKER)}}
        _install_fake_restore(monkeypatch, {source: mismatched})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        result = loader.load(self._single_backbone_reference_params())

        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["action_token_embed"]["kernel"], _FRESH_MARKER)
        np.testing.assert_array_equal(result["value_function"]["head"]["kernel"], _FRESH_MARKER)

    @staticmethod
    def _observation_proprio_source() -> dict[str, Any]:
        backbone = {
            "proj_in": {"kernel": _filled((2, 3), _LOADED_MARKER)},
            "blocks": {"0": {"attn1": {"query": {"kernel": _filled((4, 4), _LOADED_MARKER)}}}},
            "proprio_token_embed": {"kernel": _filled((2, 8), _LOADED_MARKER)},
        }
        return {"critic": {"params": {"backbone": backbone, "vae": {"decoder": {"kernel": _filled((3, 3), 1.0)}}}}}

    @staticmethod
    def _observation_proprio_reference_params() -> dict[str, Any]:
        def backbone() -> dict[str, Any]:
            return {
                "proj_in": {"kernel": _filled((2, 3), _FRESH_MARKER)},
                "blocks": {0: {"attn1": {"query": {"kernel": _filled((4, 4), _FRESH_MARKER)}}}},
                "proprio_token_embed": {"kernel": _filled((2, 8), _FRESH_MARKER)},
            }

        return {
            "backbone": backbone(),
            "vae": {"decoder": {"kernel": _filled((3, 3), _FRESH_MARKER)}},
        }

    def test_an_observation_proprio_keeps_its_place_and_needs_no_record(self, monkeypatch, tmp_path):
        source = self._checkpoint(tmp_path, "source", None)
        _install_fake_restore(monkeypatch, {source: self._observation_proprio_source()})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source)

        result = loader.load(self._observation_proprio_reference_params())

        np.testing.assert_array_equal(result["backbone"]["proprio_token_embed"]["kernel"], _LOADED_MARKER)

    @pytest.mark.parametrize("recorded", _UNACCEPTABLE_RECORDS)
    def test_video_and_experts_warm_start_refuses_a_video_model_with_candidate_action_modules_of_another_convention(
        self, monkeypatch, tmp_path, recorded
    ):
        video = self._checkpoint(tmp_path, "video", recorded)
        experts = self._checkpoint(tmp_path, "experts", joint_config.TOKEN_POSITION_CONVENTION)
        sources = TestVideoModelAndExpertsWarmStartWeightLoader()._sources()
        sources["video_ckpt"]["critic"]["params"]["backbone"].update(self._candidate_action_modules(_LOADED_MARKER))
        _install_fake_restore(monkeypatch, {video: sources["video_ckpt"], experts: sources["experts_ckpt"]})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.VideoModelAndExpertsWarmStartWeightLoader(
            video_params_path=video, experts_params_path=experts
        )
        reference = {"backbone": _mot_backbone_reference()}
        reference["backbone"].update(self._candidate_action_modules(_FRESH_MARKER))

        with pytest.raises(ValueError, match="token position convention"):
            loader.load(reference)

    def test_a_video_only_backbone_warm_starts_a_destination_that_reads_none_of_its_candidate_action_modules(
        self, monkeypatch, tmp_path
    ):
        """A video model into an expert model: the destination has experts and no candidate-action modules, so
        whatever the source holds beyond its video backbone is not copied, and no record is needed."""
        source = self._checkpoint(tmp_path, "video_model", None)
        video_model = self._single_backbone_source(candidate_modules=True, value_function=False)
        _install_fake_restore(monkeypatch, {source: video_model})
        self._check_the_record(monkeypatch)
        loader = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path=source, restore_destination_only=True)

        result = loader.load(_mot_reference_params())

        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)
        assert "action_token_embed" not in result["backbone"]


class TestPolyakTargetExperts:
    """A Polyak target expert is built as a copy of its online expert, so a restore never leaves one fresh beside an
    online expert that it restores: the target would start as a random copy of a trained expert."""

    _TARGET_MARKER = 5.0

    @classmethod
    def _source(cls, *, experts: bool, targets: bool) -> dict[str, Any]:
        backbone = _source_backbone()
        if experts:
            backbone["mot_experts"] = _expert_tree(_LOADED_MARKER, "0")
        if targets:
            backbone["mot_target_experts"] = _expert_tree(cls._TARGET_MARKER, "0")
        vae = {"decoder": {"kernel": _filled((3, 3), _LOADED_MARKER)}}
        return {"critic": {"params": {"backbone": backbone, "vae": vae}}}

    def test_a_source_with_online_experts_and_no_targets_is_refused(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"source": self._source(experts=True, targets=False)})

        with pytest.raises(ValueError, match="holds no matching Polyak target experts"):
            weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="source").load(
                _reference_with_target_experts()
            )

    def test_a_video_only_source_leaves_the_online_experts_and_their_targets_fresh(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"source": self._source(experts=False, targets=False)})

        result = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="source").load(
            _reference_with_target_experts()
        )

        np.testing.assert_array_equal(result["backbone"]["proj_in"]["kernel"], _LOADED_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _FRESH_MARKER)
        np.testing.assert_array_equal(result["backbone"]["mot_target_experts"][0]["readout_tokens"], _FRESH_MARKER)

    def test_a_source_with_online_experts_and_targets_restores_both(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"source": self._source(experts=True, targets=True)})

        result = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="source").load(
            _reference_with_target_experts()
        )

        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)
        np.testing.assert_array_equal(
            result["backbone"]["mot_target_experts"][0]["readout_tokens"], self._TARGET_MARKER
        )

    def test_a_destination_without_targets_is_not_affected_by_online_experts_in_the_source(self, monkeypatch):
        _install_fake_restore(monkeypatch, {"source": self._source(experts=True, targets=False)})

        result = weight_loaders.JointCheckpointWarmStartWeightLoader(params_path="source").load(_mot_reference_params())

        np.testing.assert_array_equal(result["backbone"]["mot_experts"][0]["readout_tokens"], _LOADED_MARKER)
        assert "mot_target_experts" not in result["backbone"]


class TestDivideVelocityHeadOutputs:
    @staticmethod
    def _flat_params(rng: np.random.Generator) -> dict[tuple[str, ...], np.ndarray]:
        head = ("backbone", "mot_experts", "0", "velocity_heads", "0")
        return {
            (*head, "kernel"): rng.normal(size=(8, 4)).astype(np.float32),
            (*head, "bias"): rng.normal(size=(4,)).astype(np.float32),
            ("backbone", "mot_target_experts", "0", "velocity_heads", "0", "kernel"): rng.normal(size=(8, 4)).astype(
                np.float32
            ),
            ("backbone", "mot_experts", "0", "layers", "0", "kernel"): rng.normal(size=(8, 4)).astype(np.float32),
        }

    def test_widened_statistics_give_the_same_actions(self):
        """Dividing the head by k and widening the quantile scale by k around the same center leaves the
        unnormalized action unchanged."""
        rng = np.random.default_rng(0)
        flat = self._flat_params(rng)
        divisors = (1.0, 4.0, 1.5, 2.0)
        divided = weight_loaders.divide_velocity_head_outputs(flat, divisors)
        head = ("backbone", "mot_experts", "0", "velocity_heads", "0")
        hidden = rng.normal(size=(3, 8)).astype(np.float32)
        center, half = rng.normal(size=4), rng.uniform(0.1, 1.0, size=4)
        old = center + half * (hidden @ flat[(*head, "kernel")] + flat[(*head, "bias")])
        new = center + half * np.asarray(divisors) * (hidden @ divided[(*head, "kernel")] + divided[(*head, "bias")])
        np.testing.assert_allclose(new, old, rtol=1e-5, atol=1e-5)

    def test_divides_target_heads_and_leaves_other_layers(self):
        rng = np.random.default_rng(1)
        flat = self._flat_params(rng)
        divided = weight_loaders.divide_velocity_head_outputs(flat, (2.0, 2.0, 2.0, 2.0))
        target = ("backbone", "mot_target_experts", "0", "velocity_heads", "0", "kernel")
        other = ("backbone", "mot_experts", "0", "layers", "0", "kernel")
        np.testing.assert_allclose(divided[target], flat[target] / 2.0)
        np.testing.assert_array_equal(divided[other], flat[other])

    @pytest.mark.parametrize("divisors", [(1.0, 2.0), (1.0, 0.0, 1.0, 1.0)])
    def test_refuses_divisors_that_do_not_fit(self, divisors):
        with pytest.raises(ValueError, match="expert_action_output_divisors"):
            weight_loaders.divide_velocity_head_outputs(self._flat_params(np.random.default_rng(2)), divisors)

    def test_refuses_params_without_a_velocity_head(self):
        with pytest.raises(ValueError, match="no velocity head"):
            weight_loaders.divide_velocity_head_outputs({("backbone", "x", "kernel"): np.ones((2, 2))}, (1.0, 1.0))
