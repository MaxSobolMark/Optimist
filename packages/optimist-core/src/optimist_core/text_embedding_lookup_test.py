import json
import logging
import os
import pickle
import types

import ml_dtypes
import numpy as np
import pytest

from optimist.video_prediction.backbones import ltx_testing as _ltx_testing
import optimist_core.text_embedding_lookup as text_embedding_lookup
from optimist_data import argus_step_tables as _argus_step_tables
from optimist_data import lerobot_rl_dataset as _lerobot_rl_dataset


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    # Redirect `~/.cache/optimist` → tmp so pack files don't pollute the user's
    # real cache (and vice-versa: we get a clean slate per test).
    monkeypatch.setenv("OPTIMIST_DATA_HOME", str(tmp_path / "_cache"))


def _write_dir(
    dir_path, manifest: dict[str, str], embeddings: dict[str, np.ndarray], masks: dict[str, np.ndarray] | None = None
) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    with open(dir_path / "prompts.json", "w") as f:
        json.dump(manifest, f)
    for key, emb in embeddings.items():
        np.save(dir_path / f"{key}.npy", emb)
    if masks is None:
        masks = {key: np.ones(embedding.shape[-2], dtype=np.bool_) for key, embedding in embeddings.items()}
    if masks:
        for key, mask in masks.items():
            np.save(dir_path / f"{key}.mask.npy", mask)


def test_prompt_text_embedding_lookup_success(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "stack blocks"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
    )

    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    transformed = lookup({"prompt": np.asarray("stack blocks"), "actions": np.zeros((12, 7), dtype=np.float32)})

    assert "text_embeddings" in transformed
    assert transformed["text_embeddings"].shape == (3, 5)
    assert transformed["text_embeddings"].dtype == ml_dtypes.bfloat16


def test_prompt_text_embedding_lookup_missing_prompt(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "stack blocks"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
    )

    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    with pytest.raises(KeyError, match="not found"):
        lookup({"prompt": "different prompt"})


def test_prompt_text_embedding_lookup_punctuation_insensitive(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "Open the drawer."},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
    )

    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    transformed = lookup({"prompt": np.asarray("open the drawer"), "actions": np.zeros((12, 7), dtype=np.float32)})

    assert "text_embeddings" in transformed
    assert transformed["text_embeddings"].shape == (3, 5)


def test_pack_is_memmap_backed(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "a", "task_001": "b"},
        {
            "task_000": np.full((3, 5), 7.0, dtype=np.float32),
            "task_001": np.full((2, 5), 9.0, dtype=np.float32),
        },
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    lookup({"prompt": "a"})  # trigger pack build + load

    assert lookup._packs is not None
    pack = lookup._packs[0]
    # `np.load(..., mmap_mode='r')` returns a memmap subclass.
    assert isinstance(pack.embeddings, np.memmap)
    # Sliced views should not trigger a copy — same base buffer.
    slice_ = pack.get("a")[0]
    assert slice_.base is pack.embeddings or slice_.base is pack.embeddings.base


def test_pack_built_once_and_reused(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "hello"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
    )
    lookup1 = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    _ = lookup1({"prompt": "hello"})

    pack_dir = text_embedding_lookup._pack_dir_for(str(embeddings_dir), "prompts.json")
    pack_file = pack_dir / text_embedding_lookup._PACK_FILENAME
    mtime = pack_file.stat().st_mtime

    # A second lookup shouldn't rebuild — pack mtime stays put.
    lookup2 = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    _ = lookup2({"prompt": "hello"})
    assert pack_file.stat().st_mtime == mtime


def test_pack_rebuilt_when_manifest_changes(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "hello"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
    )
    lookup1 = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    _ = lookup1({"prompt": "hello"})
    pack_file = (
        text_embedding_lookup._pack_dir_for(str(embeddings_dir), "prompts.json") / text_embedding_lookup._PACK_FILENAME
    )
    old_mtime = pack_file.stat().st_mtime

    # Rewrite manifest with a different prompt text.
    with open(embeddings_dir / "prompts.json", "w") as f:
        json.dump({"task_000": "goodbye"}, f)

    lookup2 = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    _ = lookup2({"prompt": "goodbye"})
    assert pack_file.stat().st_mtime > old_mtime


def test_lookup_is_pickle_safe_without_data(tmp_path):
    """Pickling the lookup must not carry embedding data across the boundary.

    This is the whole point of the refactor: DataLoader workers pickle/unpickle
    the transform but should open the memmap themselves, not receive a copy.
    """
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "hello"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    _ = lookup({"prompt": "hello"})  # populate cache on source side
    assert lookup._packs is not None  # loaded

    # Round-trip through pickle.
    blob = pickle.dumps(lookup)
    restored = pickle.loads(blob)
    assert restored._packs is None  # caches were NOT pickled
    assert restored.embeddings_dir == str(embeddings_dir)

    # On first access, the restored lookup opens the memmap itself.
    transformed = restored({"prompt": "hello"})
    assert transformed["text_embeddings"].shape == (3, 5)
    assert transformed["text_embeddings"].dtype == ml_dtypes.bfloat16
    np.testing.assert_array_equal(
        np.asarray(transformed["text_embeddings"]).astype(np.float32),
        np.ones((3, 5), dtype=np.float32),
    )

    # Pickle blob is tiny: just the config, not the data.
    assert len(blob) < 2048


def test_multiple_dirs_later_overrides_earlier(tmp_path):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _write_dir(
        dir_a,
        {"t0": "shared_prompt", "t1": "only_in_a"},
        {
            "t0": np.full((2, 3), 1.0, dtype=np.float32),
            "t1": np.full((2, 3), 2.0, dtype=np.float32),
        },
    )
    _write_dir(
        dir_b,
        {"t0": "shared_prompt", "t2": "only_in_b"},
        {
            "t0": np.full((2, 3), 10.0, dtype=np.float32),  # overrides dir_a
            "t2": np.full((2, 3), 20.0, dtype=np.float32),
        },
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup((str(dir_a), str(dir_b)))

    shared = lookup({"prompt": "shared_prompt"})["text_embeddings"]
    only_a = lookup({"prompt": "only_in_a"})["text_embeddings"]
    only_b = lookup({"prompt": "only_in_b"})["text_embeddings"]

    np.testing.assert_array_equal(np.asarray(shared).astype(np.float32), np.full((2, 3), 10.0))
    np.testing.assert_array_equal(np.asarray(only_a).astype(np.float32), np.full((2, 3), 2.0))
    np.testing.assert_array_equal(np.asarray(only_b).astype(np.float32), np.full((2, 3), 20.0))


def test_masks_packed_when_present(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    mask = np.array([True, True, False, False, True], dtype=np.bool_)
    _write_dir(
        embeddings_dir,
        {"task_000": "masked prompt", "uncond": "uncond prompt"},
        {
            "task_000": np.ones((5, 4), dtype=np.float32),
            "uncond": np.ones((5, 4), dtype=np.float32),
        },
        masks={
            "task_000": mask,
            "uncond": np.ones((5,), dtype=np.bool_),
        },
    )

    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    result = lookup({"prompt": "masked prompt"})
    assert "text_embeddings_mask" in result
    np.testing.assert_array_equal(np.asarray(result["text_embeddings_mask"]), mask)


def test_missing_mask_is_rejected(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "hello"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32)},
        masks={},
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    with pytest.raises(FileNotFoundError, match=r"task_000\.mask\.npy"):
        lookup({"prompt": "hello"})


def test_num_embeddings_and_shape(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"t0": "a", "t1": "b", "t2": "c"},
        {
            "t0": np.ones((7, 8), dtype=np.float32),
            "t1": np.ones((7, 8), dtype=np.float32),
            "t2": np.ones((7, 8), dtype=np.float32),
        },
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    assert lookup.num_embeddings == 3
    assert lookup.embedding_shape == (7, 8)


def test_opposite_prompt_uses_its_own_mask(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    original_mask = np.array([True, False, False], dtype=np.bool_)
    opposite_mask = np.array([True, True, False], dtype=np.bool_)
    _write_dir(
        embeddings_dir,
        {"original": "open drawer", "opposite": "close drawer"},
        {
            "original": np.ones((3, 5), dtype=np.float32),
            "opposite": np.ones((3, 5), dtype=np.float32),
        },
        masks={"original": original_mask, "opposite": opposite_mask},
    )
    opposite_mapping_path = tmp_path / "opposites.json"
    with open(opposite_mapping_path, "w") as f:
        json.dump({"open drawer": "close drawer"}, f)
    embedding_lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    transform = text_embedding_lookup.OppositePromptTextEmbeddingLookup(
        embedding_lookup,
        str(opposite_mapping_path),
    )

    result = transform(embedding_lookup({"prompt": "open drawer"}))

    np.testing.assert_array_equal(result["text_embeddings_mask"], original_mask)
    np.testing.assert_array_equal(result["opposite_text_embeddings_mask"], opposite_mask)


def test_trusted_pack_skips_manifest_validation(tmp_path, monkeypatch):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "hello"},
        {"task_000": np.ones((3, 5), dtype=np.float32)},
    )
    assert text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir)).num_embeddings == 1

    monkeypatch.setenv(text_embedding_lookup._TRUST_EXISTING_PACKS_ENV, "0")
    text_embedding_lookup.trust_existing_packs()

    def fail_manifest_load(*_):
        raise AssertionError("trusted packs must not reload the manifest")

    monkeypatch.setattr(text_embedding_lookup, "_load_prompt_manifest", fail_manifest_load)

    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    transformed = lookup({"prompt": "hello"})
    np.testing.assert_array_equal(
        np.asarray(transformed["text_embeddings"]).astype(np.float32),
        np.ones((3, 5), dtype=np.float32),
    )


def test_trusted_pack_fails_if_coordinated_validation_did_not_materialize_it(tmp_path, monkeypatch):
    monkeypatch.setenv(text_embedding_lookup._TRUST_EXISTING_PACKS_ENV, "1")
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(tmp_path / "missing"))

    with pytest.raises(FileNotFoundError, match="coordinated validation"):
        _ = lookup.num_embeddings


def test_trusted_pack_requires_pack_mask(tmp_path, monkeypatch):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "hello", "uncond": "unconditional"},
        {
            "task_000": np.ones((3, 5), dtype=np.float32),
            "uncond": np.ones((3, 5), dtype=np.float32),
        },
        masks={
            "task_000": np.ones((3,), dtype=np.bool_),
            "uncond": np.ones((3,), dtype=np.bool_),
        },
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))
    assert lookup.num_embeddings == 2
    pack_dir = text_embedding_lookup._pack_dir_for(str(embeddings_dir), "prompts.json")
    (pack_dir / text_embedding_lookup._PACK_MASK_FILENAME).unlink()
    monkeypatch.setenv(text_embedding_lookup._TRUST_EXISTING_PACKS_ENV, "1")

    with pytest.raises(FileNotFoundError, match=r"_pack_mask\.npy"):
        _ = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir)).num_embeddings


def test_prompt_allowlist_accepts_normalized_matches_and_rejects_other_store_prompts(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(
        embeddings_dir,
        {"task_000": "sort all the blocks", "subtask_000": "Place blue block in red tray"},
        {"task_000": np.ones((1, 3, 5), dtype=np.float32), "subtask_000": np.ones((1, 3, 5), dtype=np.float32)},
    )
    allowlist = text_embedding_lookup.PromptAllowlist(["Place blue block in red tray"])
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))

    accepted = lookup(allowlist({"prompt": np.asarray("place blue block in red tray!")}))

    assert accepted["text_embeddings"].shape == (3, 5)
    with pytest.raises(ValueError, match="not one of the accepted prompts"):
        allowlist({"prompt": "sort all the blocks"})
    assert lookup({"prompt": "sort all the blocks"})["text_embeddings"].shape == (3, 5)


def test_prompt_allowlist_needs_a_prompt_and_at_least_one_allowed_prompt():
    with pytest.raises(ValueError, match="at least one"):
        text_embedding_lookup.PromptAllowlist([])
    with pytest.raises(KeyError, match="prompt"):
        text_embedding_lookup.PromptAllowlist(["stack blocks"])({})


def _write_prebuilt_store(dir_path, valid_rows_by_prompt: dict[str, np.ndarray], seq_len: int) -> None:
    """Write `prompts.json` and a prebuilt valid-token pack of `valid_rows_by_prompt` into `dir_path`."""
    dir_path.mkdir(parents=True, exist_ok=True)
    manifest = {f"p{i}": text for i, text in enumerate(valid_rows_by_prompt)}
    with open(dir_path / "prompts.json", "w") as f:
        json.dump(manifest, f)
    dim = next(iter(valid_rows_by_prompt.values())).shape[1]
    text_embedding_lookup.write_valid_token_pack(
        dir_path,
        manifest,
        valid_rows_by_prompt.items(),
        total_rows=sum(rows.shape[0] for rows in valid_rows_by_prompt.values()),
        seq_len=seq_len,
        dim=dim,
    )


def test_valid_token_pack_pads_to_sequence_length(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_prebuilt_store(
        embeddings_dir,
        {
            "Pick up the cup.": np.full((2, 4), 3.0, dtype=np.float32),
            "Open the drawer.": np.full((5, 4), 5.0, dtype=np.float32),
        },
        seq_len=6,
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))

    result = lookup({"prompt": "pick up the cup"})

    expected = np.zeros((6, 4), dtype=np.float32)
    expected[:2] = 3.0
    np.testing.assert_array_equal(np.asarray(result["text_embeddings"]).astype(np.float32), expected)
    np.testing.assert_array_equal(result["text_embeddings_mask"], [True, True, False, False, False, False])
    assert lookup.embedding_shape == (6, 4)
    assert lookup.num_embeddings == 2


def test_prebuilt_pack_takes_precedence_over_per_prompt_files(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_dir(embeddings_dir, {"p0": "hello"}, {"p0": np.full((3, 4), 1.0, dtype=np.float32)})
    _write_prebuilt_store(embeddings_dir, {"hello": np.full((2, 4), 7.0, dtype=np.float32)}, seq_len=3)

    embedding = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))({"prompt": "hello"})[
        "text_embeddings"
    ]

    np.testing.assert_array_equal(np.asarray(embedding).astype(np.float32)[:2], np.full((2, 4), 7.0))
    assert not text_embedding_lookup._pack_dir_for(str(embeddings_dir), "prompts.json").exists()


def test_prebuilt_pack_for_another_manifest_is_rejected(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_prebuilt_store(embeddings_dir, {"hello": np.ones((2, 4), dtype=np.float32)}, seq_len=3)
    with open(embeddings_dir / "prompts.json", "w") as f:
        json.dump({"p0": "goodbye"}, f)

    with pytest.raises(ValueError, match="different prompt manifest"):
        _ = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir)).num_embeddings


def test_write_valid_token_pack_rejects_wrong_row_total(tmp_path):
    manifest = {"p0": "hello"}
    with pytest.raises(ValueError, match="expected 5"):
        text_embedding_lookup.write_valid_token_pack(
            tmp_path, manifest, [("hello", np.ones((2, 4), dtype=np.float32))], total_rows=5, seq_len=3, dim=4
        )
    assert not (tmp_path / text_embedding_lookup._PACK_FILENAME).exists()


def test_write_valid_token_pack_rejects_rows_longer_than_sequence(tmp_path):
    with pytest.raises(ValueError, match=r"\[1\.\.3, 4\]"):
        text_embedding_lookup.write_valid_token_pack(
            tmp_path, {"p0": "hello"}, [("hello", np.ones((4, 4), dtype=np.float32))], total_rows=4, seq_len=3, dim=4
        )


def test_trusted_prebuilt_pack_skips_manifest_validation(tmp_path, monkeypatch):
    embeddings_dir = tmp_path / "embeddings"
    _write_prebuilt_store(embeddings_dir, {"hello": np.full((2, 4), 2.0, dtype=np.float32)}, seq_len=3)
    monkeypatch.setenv(text_embedding_lookup._TRUST_EXISTING_PACKS_ENV, "1")

    def fail_manifest_load(*_):
        raise AssertionError("trusted packs must not reload the manifest")

    monkeypatch.setattr(text_embedding_lookup, "_load_prompt_manifest", fail_manifest_load)

    mask = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))({"prompt": "hello"})[
        "text_embeddings_mask"
    ]
    np.testing.assert_array_equal(mask, [True, True, False])


def _write_variants(path, variants: dict[str, list[str]]) -> str:
    with open(path, "w") as f:
        json.dump(variants, f)
    return str(path)


def test_prompt_variant_sampler_canonical_mode_uses_rewrite(tmp_path):
    variants_path = _write_variants(
        tmp_path / "variants.json",
        {"grab the lunch bag with your left hand": ["Grab the lunch bag with the left arm.", "Pick up the lunch bag."]},
    )
    sampler = text_embedding_lookup.PromptVariantSampler(variants_path, frozenset({"robocoin_a"}), mode="canonical")

    result = sampler({"prompt": "Grab the lunch bag with your left hand.", "dataset_id": "robocoin_a", "state": 1})

    assert result == {"prompt": "Grab the lunch bag with the left arm.", "dataset_id": "robocoin_a", "state": 1}


def test_prompt_variant_sampler_sample_mode_draws_every_variant(tmp_path):
    variants = ["Fold the shirt.", "Fold up the shirt.", "Please fold the shirt."]
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(tmp_path / "variants.json", {"fold the shirt": variants}), frozenset({"abc_130k"})
    )

    drawn = {sampler({"prompt": "fold the shirt", "dataset_id": "abc_130k"})["prompt"] for _ in range(200)}

    assert drawn == set(variants)


def test_prompt_variant_sampler_leaves_other_datasets_and_inference_inputs_alone(tmp_path):
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(tmp_path / "variants.json", {"fold the shirt": ["Fold the shirt."]}),
        frozenset({"abc_130k"}),
        drop_dataset_id=True,
    )

    other = sampler({"prompt": "open the drawer", "dataset_id": "xarm_packing"})
    inference = sampler({"prompt": "open the drawer"})

    assert other == {"prompt": "open the drawer"}
    assert inference == {"prompt": "open the drawer"}


def test_prompt_variant_sampler_rejects_covered_prompt_without_variants(tmp_path):
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(tmp_path / "variants.json", {"fold the shirt": ["Fold the shirt."]}), frozenset({"abc_130k"})
    )

    with pytest.raises(KeyError, match="no variants"):
        sampler({"prompt": "open the drawer", "dataset_id": "abc_130k"})


def test_prompt_variant_sampler_keeps_verbatim_prompts(tmp_path):
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(tmp_path / "variants.json", {"fold the shirt": ["Fold the shirt."]}),
        frozenset({"abc_130k"}),
        mode="canonical",
    )
    verbatim_key = text_embedding_lookup.VERBATIM_PROMPTS_KEY

    verbatim = sampler(
        {"prompt": "Grasp the collar", "latent_prompts": ("Lift it",), "dataset_id": "abc_130k", verbatim_key: True}
    )
    rewritten = sampler({"prompt": "fold the shirt", "dataset_id": "abc_130k", verbatim_key: False})

    assert verbatim == {"prompt": "Grasp the collar", "latent_prompts": ("Lift it",), "dataset_id": "abc_130k"}
    assert rewritten == {"prompt": "Fold the shirt.", "dataset_id": "abc_130k"}


def test_prompt_variant_sampler_is_pickle_safe_without_loaded_variants(tmp_path):
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(tmp_path / "variants.json", {"fold the shirt": ["Fold the shirt."]}),
        frozenset({"abc_130k"}),
        mode="canonical",
    )
    sampler({"prompt": "fold the shirt", "dataset_id": "abc_130k"})

    restored = pickle.loads(pickle.dumps(sampler))

    assert restored._variants is None
    assert restored({"prompt": "Fold the shirt", "dataset_id": "abc_130k"})["prompt"] == "Fold the shirt."


def test_variants_feed_the_embedding_lookup(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    _write_prebuilt_store(
        embeddings_dir,
        {"Grab the cup with the left arm.": np.full((2, 4), 4.0, dtype=np.float32)},
        seq_len=3,
    )
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(tmp_path / "variants.json", {"grab cup left gripper": ["Grab the cup with the left arm."]}),
        frozenset({"robocoin_a"}),
        mode="canonical",
        drop_dataset_id=True,
    )
    lookup = text_embedding_lookup.PromptTextEmbeddingLookup(str(embeddings_dir))

    result = lookup(sampler({"prompt": "Grab cup left gripper", "dataset_id": "robocoin_a"}))

    np.testing.assert_array_equal(result["text_embeddings_mask"], [True, True, False])
    assert "dataset_id" not in result


def test_valid_token_pack_files_use_default_permissions(tmp_path):
    embeddings_dir = tmp_path / "embeddings"
    old_umask = os.umask(0o022)
    try:
        _write_prebuilt_store(embeddings_dir, {"hello": np.ones((2, 4), dtype=np.float32)}, seq_len=3)
    finally:
        os.umask(old_umask)

    for name in ("_pack.npy", "_pack_index.json", "_pack_meta.json"):
        assert (embeddings_dir / name).stat().st_mode & 0o777 == 0o644


def _latent_prompt_lookup(tmp_path, *, num_latent_text_slots: int, seq_len: int = 8):
    embeddings_dir = tmp_path / "embeddings"
    _write_prebuilt_store(
        embeddings_dir,
        {
            "Pick up the cup.": np.full((2, 4), 1.0, dtype=np.float32),
            "Open the drawer.": np.full((3, 4), 2.0, dtype=np.float32),
            "Close the drawer.": np.full((2, 4), 3.0, dtype=np.float32),
            "Wipe the table.": np.full((4, 4), 4.0, dtype=np.float32),
        },
        seq_len=seq_len,
    )
    return text_embedding_lookup.PromptTextEmbeddingLookup(
        str(embeddings_dir), num_latent_text_slots=num_latent_text_slots
    )


def test_latent_prompts_pack_behind_the_sample_prompt(tmp_path):
    lookup = _latent_prompt_lookup(tmp_path, num_latent_text_slots=3)

    result = lookup(
        {
            "prompt": "pick up the cup",
            "latent_prompts": ("pick up the cup", "open the drawer", "open the drawer", "pick up the cup"),
        }
    )

    packed = np.asarray(result["text_embeddings"]).astype(np.float32)[:, 0]
    np.testing.assert_array_equal(packed, [1, 1, 2, 2, 2, 0, 0, 0])
    np.testing.assert_array_equal(result["text_embeddings_mask"], [1, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        result["latent_text_masks"], [[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0, 0], [0] * 8]
    )
    np.testing.assert_array_equal(result["latent_text_slots"], [0, 1, 1, 0])
    assert "latent_prompts" not in result


def test_latent_prompts_beyond_the_slots_or_rows_or_store_keep_the_previous_prompt(tmp_path):
    lookup = _latent_prompt_lookup(tmp_path, num_latent_text_slots=3)

    result = lookup(
        {
            "prompt": "pick up the cup",
            # "wipe the table" no longer fits in the 8 rows and "unknown" has no embedding.
            "latent_prompts": ("open the drawer", "wipe the table", "unknown", "close the drawer", "close the drawer"),
        }
    )

    np.testing.assert_array_equal(result["latent_text_slots"], [1, 1, 1, 2, 2])

    two_slots = _latent_prompt_lookup(tmp_path / "two", num_latent_text_slots=2)
    result = two_slots({"prompt": "pick up the cup", "latent_prompts": ("open the drawer", "close the drawer")})
    np.testing.assert_array_equal(result["latent_text_slots"], [1, 1])


def _prompt_with_rows(value: float, num_rows: int, seq_len: int = 8) -> tuple[np.ndarray, np.ndarray]:
    embedding = np.zeros((seq_len, 4), dtype=np.float32)
    embedding[:num_rows] = value
    return embedding, np.arange(seq_len) < num_rows


def test_pack_latent_prompt_embeddings_matches_the_lookup_packing(tmp_path):
    lookup = _latent_prompt_lookup(tmp_path, num_latent_text_slots=3)
    looked_up = lookup(
        {
            "prompt": "pick up the cup",
            "latent_prompts": ("pick up the cup", "open the drawer", "open the drawer", "pick up the cup"),
        }
    )

    packed = text_embedding_lookup.pack_latent_prompt_embeddings(
        [_prompt_with_rows(1.0, 2), _prompt_with_rows(2.0, 3)], [0, 1, 1, 0], num_slots=3, seq_len=8
    )

    assert set(packed) == {"text_embeddings", "text_embeddings_mask", "latent_text_masks", "latent_text_slots"}
    for key, expected in packed.items():
        np.testing.assert_array_equal(np.asarray(looked_up[key]).astype(expected.dtype), expected)
    assert packed["latent_text_slots"].dtype == np.int32
    assert packed["latent_text_masks"].dtype == np.bool_
    np.testing.assert_array_equal(packed["latent_text_masks"][0], packed["text_embeddings_mask"])


def test_pack_latent_prompt_embeddings_numbers_slots_by_first_use_and_leaves_unread_prompts_out():
    packed = text_embedding_lookup.pack_latent_prompt_embeddings(
        [_prompt_with_rows(1.0, 2), _prompt_with_rows(2.0, 1), _prompt_with_rows(3.0, 2)],
        [2, 0, 2, 1],
        num_slots=3,
        seq_len=8,
    )

    np.testing.assert_array_equal(packed["latent_text_slots"], [1, 0, 1, 2])
    np.testing.assert_array_equal(packed["text_embeddings"][:, 0], [1, 1, 3, 3, 2, 0, 0, 0])

    unread_prompt = text_embedding_lookup.pack_latent_prompt_embeddings(
        [_prompt_with_rows(1.0, 2), _prompt_with_rows(2.0, 1)], [0, 0], num_slots=2, seq_len=8
    )
    np.testing.assert_array_equal(unread_prompt["text_embeddings"][:, 0], [1, 1, 0, 0, 0, 0, 0, 0])
    assert not unread_prompt["latent_text_masks"][1].any()


def test_pack_latent_prompt_embeddings_rejects_overflow_and_bad_inputs():
    prompts = [_prompt_with_rows(1.0, 2), _prompt_with_rows(2.0, 3), _prompt_with_rows(3.0, 4)]
    with pytest.raises(ValueError, match="more than the 2 prompt slots"):
        text_embedding_lookup.pack_latent_prompt_embeddings(prompts, [0, 1, 2], num_slots=2, seq_len=8)
    with pytest.raises(ValueError, match="exceed the 8-row text buffer"):
        text_embedding_lookup.pack_latent_prompt_embeddings(prompts, [0, 1, 2], num_slots=3, seq_len=8)
    with pytest.raises(ValueError, match="reads prompt 3"):
        text_embedding_lookup.pack_latent_prompt_embeddings(prompts, [0, 3], num_slots=3, seq_len=8)
    with pytest.raises(ValueError, match="reads prompt -1"):
        text_embedding_lookup.pack_latent_prompt_embeddings(prompts, [0, -1], num_slots=3, seq_len=8)
    with pytest.raises(ValueError, match="Prompt 1 must be"):
        text_embedding_lookup.pack_latent_prompt_embeddings(
            [prompts[0], _prompt_with_rows(2.0, 3, seq_len=6)], [0, 1], num_slots=2, seq_len=8
        )
    with pytest.raises(ValueError, match="At least one prompt"):
        text_embedding_lookup.pack_latent_prompt_embeddings([], [], num_slots=2, seq_len=8)


def test_latent_prompts_are_required_when_slots_are_configured(tmp_path):
    lookup = _latent_prompt_lookup(tmp_path, num_latent_text_slots=2)
    with pytest.raises(KeyError, match="latent_prompts"):
        lookup({"prompt": "pick up the cup"})


def test_prompt_variant_sampler_draws_one_variant_per_latent_prompt(tmp_path):
    sampler = text_embedding_lookup.PromptVariantSampler(
        _write_variants(
            tmp_path / "variants.json",
            {
                "fold the shirt": ["Fold the shirt.", "Fold up the shirt."],
                "stack the shirt": ["Stack the shirt.", "Put the shirt on the pile."],
            },
        ),
        frozenset({"abc_130k"}),
    )

    for _ in range(50):
        result = sampler(
            {
                "prompt": "fold the shirt",
                "dataset_id": "abc_130k",
                "latent_prompts": ("fold the shirt", "no variants", "stack the shirt", "stack the shirt"),
            }
        )
        first, carried, second, third = result["latent_prompts"]
        assert first == carried == result["prompt"]
        assert second == third
        assert second in ("Stack the shirt.", "Put the shirt on the pile.")


def _never_dropped(prompt: str) -> bool:
    del prompt
    return False


def test_a_latent_takes_the_usable_prompt_most_of_its_frames_carry_and_the_later_one_on_a_tie():
    prompts = text_embedding_lookup.majority_latent_prompts(
        [("a", "a", "b"), ("a", "b"), ("b", "a")], leading_prompt="lead", drops_prompt=_never_dropped
    )

    assert prompts == ("a", "b", "a")


def test_empty_and_dropped_frame_prompts_are_unusable_and_the_previous_latents_prompt_is_kept():
    prompts = text_embedding_lookup.majority_latent_prompts(
        [("a",), ("", "End"), ("End",), ("b", "End", "b")],
        leading_prompt="lead",
        drops_prompt=lambda prompt: prompt == "End",
    )

    assert prompts == ("a", "a", "a", "b")


def test_leading_latents_without_a_usable_frame_take_the_leading_prompt():
    prompts = text_embedding_lookup.majority_latent_prompts(
        [("",), ("End",), ("a", "a")], leading_prompt="lead", drops_prompt=lambda prompt: prompt == "End"
    )

    assert prompts == ("lead", "lead", "a")


def test_the_prompt_filter_is_asked_about_each_nonempty_frame_prompt_exactly_as_written():
    asked = []

    def drops_prompt(prompt: str) -> bool:
        asked.append(prompt)
        return False

    text_embedding_lookup.majority_latent_prompts([("", " a ", "a")], leading_prompt="lead", drops_prompt=drops_prompt)

    assert asked == [" a ", "a"]


# =============================================================================
# Serving: per-latent prompts from a timed prompt plan
#
# A video model with three history latents reading the frame-0 step and four prediction latents of eight frames each
# (1.5 s of history and a 3 s prediction on the 32/3 Hz grid), read at the 30 fps of the YAM datasets: its history
# latents read frame 0 and its prediction latents these frames after the current one:
#   latent 0: 3 6 9 12 15 17 20 23     latent 1: 26 29 31 34 37 40 43 45
#   latent 2: 48 51 54 57 60 62 65 68  latent 3: 71 74 76 79 82 85 88 90
# =============================================================================

_FPS = 30.0
_EPISODE_PROMPT = "move the bottle"
_LATENT_OFFSETS = _ltx_testing.joint_model_config(
    "unused.json", num_latent_text_slots=5, latent_text_history_prompts=False
).latent_prompt_frame_offsets
_NUM_LATENTS = len(_LATENT_OFFSETS)


def _window(start_s: float, end_s: float, prompt: str) -> dict:
    return {"start_s": start_s, "end_s": end_s, "prompt": prompt}


def _from_schedule(windows, *, skip=()) -> tuple[str, ...]:
    return text_embedding_lookup.latent_prompts_from_schedule(
        text_embedding_lookup.prompt_windows(windows),
        _EPISODE_PROMPT,
        _LATENT_OFFSETS,
        fps=_FPS,
        skip_prompts=skip,
    )


def test_the_history_latents_read_frame_zero_and_the_prediction_latents_their_own_frames():
    assert _LATENT_OFFSETS[:3] == ((0.0,),) * 3
    assert [text_embedding_lookup.offsets_in_whole_frames(offsets, _FPS) for offsets in _LATENT_OFFSETS[3:]] == [
        [3, 6, 9, 12, 15, 17, 20, 23],
        [26, 29, 31, 34, 37, 40, 43, 45],
        [48, 51, 54, 57, 60, 62, 65, 68],
        [71, 74, 76, 79, 82, 85, 88, 90],
    ]


def test_a_latent_reads_the_step_most_of_its_frames_fall_in():
    # The first step covers latent 0's frames up to frame 17 (6 of 8), the second the rest.
    prompts = _from_schedule([_window(0.0, 0.6, "a"), _window(0.6, 20.0, "b")])

    assert prompts == ("a", "a", "a", "a", "b", "b", "b")


def test_a_tie_between_two_steps_goes_to_the_later_one():
    # Half a second is frame 15: the first step holds frames 3 6 9 12, the second 15 17 20 23.
    prompts = _from_schedule([_window(0.0, 0.5, "a"), _window(0.5, 20.0, "b")])

    assert prompts == ("a", "a", "a", "b", "b", "b", "b")


@pytest.mark.parametrize(
    ("step_boundary_s", "history_prompt"),
    [(0.0, "current"), (0.01, "previous"), (-0.01, "current")],
)
def test_the_history_latents_read_the_step_at_frame_zero_which_a_boundary_assigns_to_the_later_step(
    step_boundary_s, history_prompt
):
    # A step covers its start frame and not its end frame; 0.01 s rounds up to frame 1, so frame 0 is still
    # the previous step's there.
    prompts = _from_schedule([_window(-2.0, step_boundary_s, "previous"), _window(step_boundary_s, 20.0, "current")])

    assert prompts[:3] == (history_prompt,) * 3


def test_a_skipped_step_gives_its_frames_no_vote_and_its_latents_the_previous_prompt():
    prompts = _from_schedule([_window(0.0, 0.3, "a"), _window(0.3, 20.0, "End")], skip=("End",))

    # Frames 3 and 6 vote for "a"; every later frame is skipped, so the later latents keep "a".
    assert prompts == ("a",) * _NUM_LATENTS


@pytest.mark.parametrize("blank_prompt", ["", "   "])
def test_an_empty_step_is_a_gap_like_the_time_between_steps(blank_prompt):
    with_blank_step = _from_schedule([_window(0.0, 0.3, "a"), _window(0.3, 20.0, blank_prompt)])
    with_a_gap = _from_schedule([_window(0.0, 0.3, "a")])

    assert with_blank_step == with_a_gap == ("a",) * _NUM_LATENTS


def test_latents_before_any_usable_frame_read_the_episode_prompt():
    # The step starts at frame 48, latent 2's first, so the earlier latents read the episode prompt.
    prompts = _from_schedule([_window(1.6, 20.0, "late step")])

    assert prompts == (_EPISODE_PROMPT,) * 5 + ("late step",) * 2


def test_without_a_schedule_every_latent_reads_the_episode_prompt():
    assert _from_schedule([]) == (_EPISODE_PROMPT,) * _NUM_LATENTS
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS)

    result = transform({"prompt": _EPISODE_PROMPT})

    assert result["latent_prompts"] == (_EPISODE_PROMPT,) * _NUM_LATENTS
    assert result["latent_prompt_plan"]["schedule_windows"] is None


def test_a_skipped_episode_prompt_is_still_what_every_unlabelled_latent_reads():
    assert _from_schedule([_window(0.0, 20.0, "End")], skip=("End",)) == (_EPISODE_PROMPT,) * _NUM_LATENTS


def test_overlapping_and_unsorted_windows_are_refused():
    with pytest.raises(ValueError, match="must not overlap"):
        _from_schedule([_window(0.0, 2.0, "a"), _window(1.0, 3.0, "b")])
    with pytest.raises(ValueError, match="sorted"):
        _from_schedule([_window(2.0, 3.0, "a"), _window(0.0, 1.0, "b")])


def test_adjacent_windows_may_differ_by_float_drift():
    boundary = 0.1 + 0.2

    assert _from_schedule([_window(0.0, boundary, "a"), _window(0.3, 20.0, "b")]) == _from_schedule(
        [_window(0.0, 0.3, "a"), _window(0.3, 20.0, "b")]
    )


@pytest.mark.parametrize(
    "window",
    [_window(1.0, 1.0, "a"), _window(2.0, 1.0, "a"), _window(0.0, float("inf"), "a"), _window(float("nan"), 1.0, "a")],
)
def test_a_window_needs_finite_times_and_a_positive_length(window):
    with pytest.raises(ValueError, match="finite times"):
        text_embedding_lookup.prompt_windows([window])


def test_the_scheduled_transform_consumes_the_schedule_and_keeps_the_episode_prompt():
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=("End",))
    request = {
        "prompt": _EPISODE_PROMPT,
        "prompt_schedule": [_window(0.0, 0.6, " a "), _window(0.6, 20.0, "b")],
        "x": 1,
    }

    result = transform(request)

    assert "prompt_schedule" not in result
    assert result["prompt"] == _EPISODE_PROMPT
    assert result["x"] == 1
    assert result["latent_prompts"] == ("a", "a", "a", "a", "b", "b", "b")
    plan = result["latent_prompt_plan"]
    assert plan["latent_prompts"] == list(result["latent_prompts"])
    assert plan["schedule_windows"] == 2
    assert plan["schedule_end_s"] == 20.0
    assert not plan["schedule_ends_early"]
    assert plan["horizon_s"] == pytest.approx(3.0)
    assert "prompt_schedule" in request


def test_a_schedule_that_ends_before_the_last_frame_the_latents_read_is_reported_and_logged(caplog):
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS)

    with caplog.at_level(logging.WARNING):
        early = transform({"prompt": _EPISODE_PROMPT, "prompt_schedule": [_window(0.0, 2.0, "a")]})
        covering = transform({"prompt": _EPISODE_PROMPT, "prompt_schedule": [_window(0.0, 3.5, "a")]})

    assert early["latent_prompt_plan"]["schedule_ends_early"]
    assert not covering["latent_prompt_plan"]["schedule_ends_early"]
    assert sum("ends at 2.00 s" in record.getMessage() for record in caplog.records) == 1


@pytest.mark.parametrize(
    "packed_key",
    ["text_embeddings", "text_embeddings_mask", "text_token_ids", "latent_text_masks", "latent_text_slots"],
)
def test_a_request_that_brings_its_own_packed_prompts_is_refused_not_silently_overwritten(packed_key):
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS)

    with pytest.raises(ValueError, match=rf"also carries \['{packed_key}'\]"):
        transform({"prompt": _EPISODE_PROMPT, packed_key: np.zeros(3)})


def test_a_schedule_ending_at_the_published_horizon_covers_every_frame_the_latents_read():
    horizon_s = text_embedding_lookup.schedule_end_covering_all_frames_s(_LATENT_OFFSETS, _FPS)
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS)

    def served(last_window_end_s: float) -> dict:
        schedule = [_window(0.0, 2.7, "a"), _window(2.7, last_window_end_s, "b")]
        return transform({"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule})

    at_horizon, longer, one_frame_short = served(horizon_s), served(horizon_s + 5.0), served(horizon_s - 1.0 / _FPS)
    # Windows end before the frame their end rounds up to, so the last frame (90, at 3 s) needs an end past 3 s.
    assert horizon_s == pytest.approx(91 / _FPS)
    assert not at_horizon["latent_prompt_plan"]["schedule_ends_early"]
    assert at_horizon["latent_prompts"] == longer["latent_prompts"]
    assert one_frame_short["latent_prompt_plan"]["schedule_ends_early"]
    assert at_horizon["latent_prompt_plan"]["min_schedule_end_s"] == horizon_s
    # The last latent's frames 71 74 76 79 82 85 88 90 split 4 and 4 at 2.7 s (frame 81): frame 90 decides the tie.
    assert at_horizon["latent_prompts"][-1] == "b"
    assert served(3.0)["latent_prompts"][-1] == "a"
    assert served(3.0)["latent_prompt_plan"]["schedule_ends_early"]


def test_a_frame_two_windows_share_within_float_drift_belongs_to_the_later_window():
    # Half a second is frame 15. The first window's end drifts to just past it, so both windows claim frame 15; the
    # later one gets it, which makes the tie of latent 0's frames (3 6 9 12 | 15 17 20 23) a tie the later step wins.
    overlapping = _from_schedule([_window(0.0, 0.5000005, "a"), _window(0.5, 20.0, "b")])
    abutting = _from_schedule([_window(0.0, 0.5, "a"), _window(0.5, 20.0, "b")])

    assert overlapping == abutting == ("a", "a", "a", "b", "b", "b", "b")


def test_the_scheduled_transform_checks_its_settings():
    with pytest.raises(ValueError, match="fps"):
        text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, 0.0)
    with pytest.raises(ValueError, match="at least one frame offset"):
        text_embedding_lookup.ScheduledLatentPrompts(((0.0,), ()), _FPS)
    with pytest.raises(KeyError, match="prompt"):
        text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS)({})
    with pytest.raises(ValueError, match="cannot read the step at the current frame"):
        text_embedding_lookup.ScheduledLatentPrompts(
            _LATENT_OFFSETS, _FPS, leading="start_frame_step", one_prompt_for_every_latent=True
        )


_NOW_NEXT_PROMPT = "Now: pick up the cup. Next: pour the water."


def _one_prompt_transform() -> text_embedding_lookup.ScheduledLatentPrompts:
    return text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, one_prompt_for_every_latent=True)


@pytest.mark.parametrize(
    "schedule",
    [
        None,
        [],
        [_window(0.0, 20.0, _NOW_NEXT_PROMPT)],
        [_window(0.0, 0.5, f"  {_NOW_NEXT_PROMPT} "), _window(0.5, 1.0, ""), _window(1.0, 1.4, _NOW_NEXT_PROMPT)],
    ],
    ids=["no-schedule", "empty-schedule", "same-text", "same-text-and-gaps"],
)
def test_a_model_trained_on_one_prompt_reads_the_request_prompt_in_every_latent_under_a_schedule_that_repeats_it(
    schedule,
):
    request: dict = {"prompt": _NOW_NEXT_PROMPT}
    if schedule is not None:
        request["prompt_schedule"] = schedule

    result = _one_prompt_transform()(request)

    assert result["latent_prompts"] == (_NOW_NEXT_PROMPT,) * _NUM_LATENTS
    assert not result["latent_prompt_plan"]["schedule_ends_early"]


@pytest.mark.parametrize(
    "schedule",
    [
        [_window(0.0, 20.0, "Now: another step. Next: pour the water.")],
        [_window(0.0, 1.0, _NOW_NEXT_PROMPT), _window(1.0, 20.0, "pour the water")],
        [_window(2.0, 3.0, "pour the water")],
    ],
    ids=["other-text", "later-window-differs", "late-window-differs"],
)
def test_a_model_trained_on_one_prompt_refuses_a_schedule_that_brings_other_text(schedule):
    request = {"prompt": _NOW_NEXT_PROMPT, "prompt_schedule": schedule}

    with pytest.raises(ValueError, match="only repeat the request's prompt"):
        _one_prompt_transform()(request)
    served_by_steps = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS)(request)
    assert set(served_by_steps["latent_prompts"]) != {_NOW_NEXT_PROMPT}


# The training rule, `BaseLeRobotRlDataset._latent_prompts` over a step table whose steps are led by their arm, is
# what a schedule built from the same steps must give.

_EPISODE_FRAMES = 400
_SKIP_PROMPTS = ("End",)
# (first frame, end frame, text, arm); the gap at frames 200-229 has no step.
_STEPS = (
    (0, 40, "grab the bottle", "left"),
    (40, 90, "move to the right hand", "both"),
    (90, 150, "End", ""),
    (150, 200, "End", "right"),
    (230, 300, "hand over the bottle", "right"),
    (300, 400, "place the bottle", ""),
)


def _step_table(steps=_STEPS) -> _argus_step_tables.StepTable:
    return _argus_step_tables.StepTable(
        dataset="molmo_yam",
        repo_ids=("repo/a",),
        episode_repo_index=np.array([0]),
        episode_index=np.array([0]),
        episode_num_frames=np.array([_EPISODE_FRAMES]),
        episode_fps=np.array([_FPS]),
        episode_caption_index=np.array([0]),
        captions=("Move the bottle",),
        step_episode_row=np.zeros(len(steps), dtype=int),
        step_start_frame=np.array([step[0] for step in steps]),
        step_end_frame=np.array([step[1] for step in steps]),
        step_texts=tuple(step[2] for step in steps),
        step_arms=tuple(step[3] for step in steps),
    )


def _training_loader(table: _argus_step_tables.StepTable) -> types.SimpleNamespace:
    steps = _argus_step_tables.episode_step_prompts(
        table.with_arm_prefixes(),
        repo_ids=["repo/a"],
        sorted_episode_indices=[np.array([0])],
        episode_boundaries=[np.array([[0, _EPISODE_FRAMES]])],
        episode_positions=[np.array([0])],
    )
    loader = types.SimpleNamespace(
        _latent_prompt_frame_offsets=_LATENT_OFFSETS,
        _episode_boundaries=[np.array([[0, _EPISODE_FRAMES]])],
        _dataset_fps=[_FPS],
        _argus_step_prompts=steps,
        _flora_step_prompts=None,
        _flora_step_probability=1.0,
        _now_next_prompts=False,
        _prompts_at_frames=lambda ds_idx, frames, frame, lerobot_frame: pytest.fail("A labelled episode has steps."),
        _drops_instruction=lambda prompt: prompt in _SKIP_PROMPTS,
    )
    for method in ("_episode_for_frame", "_step_prompts_by_preference"):
        setattr(loader, method, types.MethodType(getattr(_lerobot_rl_dataset.BaseLeRobotRlDataset, method), loader))
    return loader


def _schedule_at(table: _argus_step_tables.StepTable, current_frame: int) -> list[dict]:
    """The steps of `table` (arm-prefixed, as the planner writes them) as windows on the clock of `current_frame`."""
    prefixed = table.with_arm_prefixes()
    return [
        _window((start - current_frame) / _FPS, (end - current_frame) / _FPS, text)
        for start, end, text in zip(
            prefixed.step_start_frame, prefixed.step_end_frame, prefixed.step_texts, strict=True
        )
    ]


# Every current frame whose 3 s horizon ends inside the episode: later frames read frames the loader clamps to the
# episode's last, which a live request cannot know.
@pytest.mark.parametrize(
    "current_frame", [0, 1, 12, 35, 38, 39, 40, 41, 89, 90, 120, 149, 150, 175, 199, 200, 225, 230, 260, 299, 300, 309]
)
def test_the_servers_prompts_for_a_schedule_are_those_the_training_loader_gives_the_same_steps(current_frame):
    table = _step_table()
    training = _lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(
        _training_loader(table), {"prompt": _EPISODE_PROMPT}, {}, 0, current_frame
    )

    serving = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS)(
        {"prompt": _EPISODE_PROMPT, "prompt_schedule": _schedule_at(table, current_frame)}
    )["latent_prompts"]

    assert serving == training


# Windows whose boundaries are not instants of a frame: the training table's steps start at the frame each boundary
# rounds up to (0.95 s is frame 28.5, so 29; 1.0333 s is frame 30.999, so 31; the float sum 0.1 + 0.2 is frame 9).
@pytest.mark.parametrize(
    ("windows", "frame_steps", "expected"),
    [
        (
            [(0.0, 0.95, "a"), (0.95, 1.0333, "b"), (1.0333, 13.4, "c")],
            [(0, 29, "a", ""), (29, 31, "b", ""), (31, 400, "c", "")],
            ("a", "a", "a", "a", "c", "c", "c"),
        ),
        (
            [(0.0, 0.1 + 0.2, "a"), (0.1 + 0.2, 13.4, "b")],
            [(0, 9, "a", ""), (9, 400, "b", "")],
            ("a", "a", "a", "b", "b", "b", "b"),
        ),
        (
            [(0.0, 0.5000005, "a"), (0.5, 0.95, "b"), (0.95, 13.4, "c")],
            [(0, 15, "a", ""), (15, 29, "b", ""), (29, 400, "c", "")],
            ("a", "a", "a", "b", "c", "c", "c"),
        ),
    ],
    ids=["frame-unaligned", "float-sum-drift", "shared-frame"],
)
def test_the_servers_prompts_for_windows_off_the_frame_grid_are_those_of_the_training_steps_they_round_to(
    windows, frame_steps, expected
):
    training = _lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(
        _training_loader(_step_table(frame_steps)), {"prompt": _EPISODE_PROMPT}, {}, 0, 0
    )
    schedule = [_window(start, end, prompt) for start, end, prompt in windows]

    serving = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS)(
        {"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule}
    )["latent_prompts"]

    assert training == expected
    assert serving == expected


def test_the_parity_steps_exercise_arm_prefixes_skips_gaps_and_the_episode_prompt():
    table = _step_table()
    all_prompts = {
        prompt
        for current_frame in (0, 38, 90, 120, 175, 200, 225, 260, 300)
        for prompt in text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS)(
            {"prompt": _EPISODE_PROMPT, "prompt_schedule": _schedule_at(table, current_frame)}
        )["latent_prompts"]
    }

    assert "left arm: grab the bottle" in all_prompts
    assert "both arms: move to the right hand" in all_prompts
    # A bare skipped text is dropped, but the same text led by an arm is a different prompt and counts.
    assert "right arm: End" in all_prompts
    assert "End" not in all_prompts
    assert _EPISODE_PROMPT in all_prompts


def test_the_servers_prompts_match_the_loaders_at_an_episodes_end_when_its_last_step_runs_to_the_end():
    table = _step_table()
    current_frame = _EPISODE_FRAMES - 30
    training = _lerobot_rl_dataset.BaseLeRobotRlDataset._latent_prompts(
        _training_loader(table), {"prompt": _EPISODE_PROMPT}, {}, 0, current_frame
    )
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS)

    serving = transform({"prompt": _EPISODE_PROMPT, "prompt_schedule": _schedule_at(table, current_frame)})

    # The frames past the end carry no prompt for the server, which keeps the previous latent's, where the loader
    # clamps them onto the last frame: the same last step here, but another prompt if the previous latent read an
    # earlier one. That is the one divergence a live request cannot avoid, and it is reported.
    assert serving["latent_prompts"] == training
    assert serving["latent_prompt_plan"]["schedule_ends_early"]


# The planner (robot side, which has no JAX) restates the rule to preview and check what a plan gives each latent. Fed
# the metadata the server publishes, it must read every plan as the server does.


# =============================================================================
# Serving a video model whose samples took the step at their start frame as their prompt
#
# That recipe left the sample's prompt in slot 0 as the step at the start frame and had no skip filter on it; the
# experts of the served model read another prompt (a sentence), which the server puts in slot 0 instead, so the video
# must never read it: the leading latents read the step at the current frame.
# =============================================================================

_SENTENCE = "Place the cup in the bin."
_DATASET_PROMPT = "stack the cups"
# (first frame, end frame, text): v1 steps carry no arm prefix of their own, a native compound says both arms.
# Frames 90-149 are a skipped step and frames 200-229 have no step.
_V1_STEPS = (
    (0, 40, "grab the cup"),
    (40, 90, "left arm: move cup right; right arm: wait"),
    (90, 150, "End"),
    (150, 200, "lift the cup"),
    (230, 300, "hand over the cup"),
    (300, 400, "place the cup"),
)
_USABLE_START_FRAMES = [0, 1, 12, 35, 38, 39, 40, 41, 89, 150, 175, 199, 230, 260, 299, 300, 309]


def _v1_step_table(steps=_V1_STEPS) -> _argus_step_tables.StepTable:
    return _argus_step_tables.StepTable(
        dataset="abc",
        repo_ids=("repo/a",),
        episode_repo_index=np.array([0]),
        episode_index=np.array([0]),
        episode_num_frames=np.array([_EPISODE_FRAMES]),
        episode_fps=np.array([_FPS]),
        episode_caption_index=np.array([0]),
        captions=("Stack the cups",),
        step_episode_row=np.zeros(len(steps), dtype=int),
        step_start_frame=np.array([step[0] for step in steps]),
        step_end_frame=np.array([step[1] for step in steps]),
        step_texts=tuple(step[2] for step in steps),
    )


def _loader_prompts(table: _argus_step_tables.StepTable, current_frame: int) -> tuple[str, ...]:
    """What the earlier training loader gave the latents of a sample starting at `current_frame`.

    It prompted a sample with the step at its start frame (the dataset's prompt where no step covers it), and each
    latent voted over its own frames' steps, leading with that sample prompt. The loader of this tree keeps the
    dataset's prompt in every labeled episode instead, so the rule is spelled out here from the pieces it shares with
    serving.
    """
    steps = _argus_step_tables.episode_step_prompts(
        table,
        repo_ids=["repo/a"],
        sorted_episode_indices=[np.array([0])],
        episode_boundaries=[np.array([[0, _EPISODE_FRAMES]])],
        episode_positions=[np.array([0])],
    )
    latent_frames = [
        [
            min(max(current_frame + frame_offset, 0), _EPISODE_FRAMES - 1)
            for frame_offset in text_embedding_lookup.offsets_in_whole_frames(offsets, _FPS)
        ]
        for offsets in _LATENT_OFFSETS
    ]
    flat_frames = np.asarray([frame for frames in latent_frames for frame in frames], dtype=np.int64)
    read = steps.episode_prompts(0, 0, np.concatenate([[current_frame], flat_frames]))
    assert read is not None
    sample_prompt = read[0] or _DATASET_PROMPT
    frame_prompts_per_latent = []
    next_frame = 1
    for frames in latent_frames:
        frame_prompts_per_latent.append(read[next_frame : next_frame + len(frames)])
        next_frame += len(frames)
    return text_embedding_lookup.majority_latent_prompts(
        frame_prompts_per_latent, leading_prompt=sample_prompt, drops_prompt=lambda prompt: prompt in _SKIP_PROMPTS
    )


def _v1_schedule_at(table: _argus_step_tables.StepTable, current_frame: int) -> list[dict]:
    return [
        _window((start - current_frame) / _FPS, (end - current_frame) / _FPS, text)
        for start, end, text in zip(table.step_start_frame, table.step_end_frame, table.step_texts, strict=True)
    ]


def _start_frame_step_transform(**fields) -> text_embedding_lookup.ScheduledLatentPrompts:
    return text_embedding_lookup.ScheduledLatentPrompts(
        _LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS, leading="start_frame_step", **fields
    )


def _served(schedule, *, transform=None) -> dict:
    transform = _start_frame_step_transform() if transform is None else transform
    return transform({"prompt": _SENTENCE, "prompt_schedule": schedule})


@pytest.mark.parametrize("current_frame", _USABLE_START_FRAMES)
def test_the_servers_prompts_are_those_of_the_loader_that_prompts_a_sample_with_its_start_frame_step(current_frame):
    table = _v1_step_table()
    training = _loader_prompts(table, current_frame)

    serving = _served(_v1_schedule_at(table, current_frame))["latent_prompts"]

    assert serving == training
    assert _DATASET_PROMPT not in serving
    assert _SENTENCE not in serving


def test_the_start_frame_parity_covers_compounds_skipped_steps_and_every_step_of_the_table():
    table = _v1_step_table()

    read = {prompt for frame in _USABLE_START_FRAMES for prompt in _loader_prompts(table, frame)}

    assert "left arm: move cup right; right arm: wait" in read
    assert {"grab the cup", "lift the cup", "hand over the cup", "place the cup"} <= read
    assert "End" not in read


@pytest.mark.parametrize("current_frame", [0, 30, 60, 160, 240])
def test_the_start_frame_rule_leaves_the_dataset_prompt_out_whether_or_not_it_differs_from_the_sentence(current_frame):
    table = _v1_step_table()
    schedule = _v1_schedule_at(table, current_frame)

    sentence_served = _served(schedule)["latent_prompts"]
    other_sentence_served = _start_frame_step_transform()(
        {"prompt": "Put the mug in the box.", "prompt_schedule": schedule}
    )["latent_prompts"]

    assert sentence_served == other_sentence_served == _loader_prompts(table, current_frame)


def test_a_tie_between_two_steps_goes_to_the_later_one_and_the_history_reads_the_step_at_frame_zero():
    served = _served([_window(-1.0, 0.5, "a"), _window(0.5, 20.0, "b")])

    assert served["latent_prompts"] == ("a", "a", "a", "b", "b", "b", "b")


def test_a_latent_without_a_usable_frame_keeps_the_previous_latents_step():
    # Frames 3 to 23 (latent 3) carry the skipped step, so it keeps the current step; the later latents' frames are
    # covered by "b".
    served = _served([_window(-1.0, 0.1, "a"), _window(0.1, 0.8, "End"), _window(0.8, 20.0, "b")])

    assert served["latent_prompts"][:4] == ("a",) * 4
    assert served["latent_prompts"][-1] == "b"


def test_the_plan_names_the_prompt_the_leading_latents_read():
    served = _served([_window(-1.0, 0.5, "a"), _window(0.5, 20.0, "b")])
    unscheduled = _start_frame_step_transform()({"prompt": _SENTENCE})

    assert served["latent_prompt_plan"]["video_leading_prompt"] == "a"
    assert unscheduled["latent_prompt_plan"]["video_leading_prompt"] == _SENTENCE
    assert unscheduled["latent_prompt_plan"]["schedule_windows"] is None


def test_without_a_schedule_every_latent_reads_the_sentence_that_the_experts_read():
    for schedule in (None, []):
        request = {"prompt": _SENTENCE} if schedule is None else {"prompt": _SENTENCE, "prompt_schedule": schedule}

        result = _start_frame_step_transform()(request)

        assert result["latent_prompts"] == (_SENTENCE,) * _NUM_LATENTS
        assert result["prompt"] == _SENTENCE


@pytest.mark.parametrize(
    "step", ["place the cup in the bin", "PLACE the cup, in the bin!", " Place the cup in the bin. "]
)
def test_a_step_that_equals_the_sentence_once_normalized_is_refused_because_a_latent_would_read_slot_zero(step):
    schedule = [_window(-1.0, 1.0, "grab the cup"), _window(1.0, 20.0, step)]

    with pytest.raises(ValueError, match="once case and punctuation are folded"):
        _served(schedule)


def test_the_default_rule_does_not_refuse_a_step_that_equals_the_episode_prompt():
    transform = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS)

    result = transform({"prompt": _SENTENCE, "prompt_schedule": [_window(-1.0, 20.0, "place the cup in the bin")]})

    assert result["latent_prompts"] == ("place the cup in the bin",) * _NUM_LATENTS
    assert "video_leading_prompt" not in result["latent_prompt_plan"]


@pytest.mark.parametrize("first_window_start_s", [0.01, 0.0333, 0.5, 3.0])
def test_a_schedule_whose_first_window_starts_after_frame_zero_is_refused(first_window_start_s):
    # 0.01 s rounds up to frame 1: the current frame has no step, where the loader's sample keeps its dataset prompt.
    with pytest.raises(ValueError, match="No prompt_schedule window covers frame 0"):
        _served([_window(first_window_start_s, 20.0, "a")])


def test_the_loader_leaves_a_sample_with_its_dataset_prompt_where_the_server_refuses_a_gap_at_frame_zero():
    table = _v1_step_table()
    gap_frame = 210
    training = _loader_prompts(table, gap_frame)

    assert training[:3] == (_DATASET_PROMPT,) * 3
    with pytest.raises(ValueError, match="No prompt_schedule window covers frame 0"):
        _served(_v1_schedule_at(table, gap_frame))


def test_a_gap_between_two_windows_at_frame_zero_is_refused_whatever_the_sentence_is():
    schedule = [_window(-3.0, -0.5, "a"), _window(0.5, 20.0, "b")]

    for sentence in (_SENTENCE, _DATASET_PROMPT):
        with pytest.raises(ValueError, match="No prompt_schedule window covers frame 0"):
            _start_frame_step_transform()({"prompt": sentence, "prompt_schedule": schedule})


def test_the_loader_gives_a_skipped_step_at_the_start_frame_to_the_leading_latents_where_the_server_refuses_it():
    table = _v1_step_table()
    skipped_frame = 100
    training = _loader_prompts(table, skipped_frame)

    assert training[:3] == ("End",) * 3
    with pytest.raises(ValueError, match="one of the texts training skips"):
        _served(_v1_schedule_at(table, skipped_frame))


def test_the_skip_filter_still_applies_to_later_frames_when_the_current_step_is_usable():
    served = _served([_window(-1.0, 0.1, "a"), _window(0.1, 20.0, "End")])

    assert served["latent_prompts"] == ("a",) * _NUM_LATENTS


@pytest.mark.parametrize("refused", ["mistake", "Adjust", " RESET both arms ", "Wipe the table."])
def test_a_request_prompt_the_experts_never_trained_on_is_refused(refused):
    transform = _start_frame_step_transform(
        refused_expert_prompts=("mistake", "adjust", "reset both arms", "Wipe the table.")
    )

    with pytest.raises(ValueError, match="never trained on"):
        transform({"prompt": refused, "prompt_schedule": [_window(-1.0, 20.0, "a")]})
    with pytest.raises(ValueError, match="never trained on"):
        transform({"prompt": refused})


def test_a_sentence_that_is_not_refused_passes_and_the_refusal_list_is_optional():
    refusing = _start_frame_step_transform(refused_expert_prompts=("mistake", "adjust"))

    assert refusing({"prompt": _SENTENCE})["prompt"] == _SENTENCE
    assert _start_frame_step_transform()({"prompt": "mistake"})["prompt"] == "mistake"


def test_the_leading_rule_does_not_change_what_the_default_rule_serves():
    default = text_embedding_lookup.ScheduledLatentPrompts(_LATENT_OFFSETS, _FPS, skip_prompts=_SKIP_PROMPTS)
    schedule = _v1_schedule_at(_v1_step_table(), 0)

    result = default({"prompt": _EPISODE_PROMPT, "prompt_schedule": schedule})

    assert set(result["latent_prompt_plan"]) == {
        "latent_prompts",
        "schedule_windows",
        "schedule_end_s",
        "schedule_ends_early",
        "horizon_s",
        "min_schedule_end_s",
    }
    assert result["latent_prompts"] == text_embedding_lookup.latent_prompts_from_schedule(
        text_embedding_lookup.prompt_windows(schedule),
        _EPISODE_PROMPT,
        _LATENT_OFFSETS,
        fps=_FPS,
        skip_prompts=_SKIP_PROMPTS,
    )
    assert default.leading == "episode_prompt"
    assert default.refused_expert_prompts == ()


# The planner (robot side, which has no JAX) restates the start-frame-step rule too, with the server's refusals. Fed the
# metadata the server publishes, it must read every plan as the server does, or refuse the plan the server refuses.
