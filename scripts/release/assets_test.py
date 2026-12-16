"""Behavioral checks for the private release inventory."""

import pytest

from scripts.release import assets as _assets


def test_shared_inputs_preserve_each_consumer_and_derived_table():
    fields = {
        ".data.argus_step_tables_dir": repr("gs://example/steps/"),
        ".data.argus_step_tables": repr([repr("example")]),
    }
    recipes = {name: {".name": repr(name), **fields} for name in ("train", "train_producer")}
    report = _assets.inventory(recipes)
    assert report["summary"]["combined_distinct_paths"] == 2
    assert report["summary"]["gcs_recipes"] == 2
    table = report["derived_paths"]["gs://example/steps/example.npz"]
    assert {item["recipe"] for item in table["consumers"]} == set(recipes)


def test_negative_embedding_masks_track_both_distillation_and_serving():
    path = "gs://example/prompt.v1.npy"
    report = _assets.inventory(
        {
            "train": {".name": repr("train"), ".model.pdd.negative_text_embeddings_path": repr(path)},
            "train_serve": {".name": repr("train_serve"), ".model.uncond_text_embeddings_path": repr(path)},
        }
    )
    mask = report["derived_paths"]["gs://example/prompt.v1.mask.npy"]
    assert {item["recipe"] for item in mask["consumers"]} == {"train", "train_serve"}


def test_new_or_ambiguous_dependencies_cannot_disappear_from_inventory():
    with pytest.raises(ValueError, match="Unclassified path"):
        _assets.inventory({"train": {".name": repr("train"), ".new_asset": repr("path/to/weights")}})
    with pytest.raises(ValueError, match="Conflicting roles"):
        _assets.inventory(
            {"train": {".name": repr("train"), ".encoder_path": repr("weights"), ".params_path": repr("weights")}}
        )
