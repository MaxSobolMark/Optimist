"""Inventory configured paths and their consumers without fetching assets.

Run from the repository root with MaxDiffusion installed. An offline snapshot
maps each recipe name to its dotted fields and their repr strings.
The JSON report includes deployment paths. Keep it outside the repository.
"""

import argparse
import ast
from collections import Counter
import dataclasses
import enum
import hashlib
import json
from pathlib import Path
import re
from typing import Any

type Snapshot = dict[str, dict[str, str]]
type Entries = dict[str, dict[str, Any]]

# Classify by field, since an identical filename can play different roles.
_FIELDS = {
    "workspace": "assets_base_dir checkpoint_base_dir",
    "cache": (
        "data_loader_dataset_cache_directory data_loader_shared_array_directory "
        "rolling_fragment_cache_root data_loader_dataset_cache_mirror"
    ),
    "queue": "latent_queue.root heldout_loss_queue.root",
    "datasets": "discover_root",
    "geometry_and_filters": (
        "arm_geometry_table_path episode_exclusion_table_path episode_exclusions_path episode_timing_path "
        "episode_unit_table_path gripper_types_path joint_exclusion_table_path rig_table_path"
    ),
    "captions_and_goals": (
        "argus_step_tables_dir flora_step_goals_dir flora_step_tables_dir subtask_annotations_path prompt_variants_path"
    ),
    "mistakes": "windows_path",
    "statistics": "assets_dir expert_proprio_stats_norm_stats_path scaling_path",
    "preprocessing": (
        "expert_proprio_stats_catalog_path rolling_fragment_catalog_path rolling_fragment_epoch_plan_path "
        "rolling_fragment_host_runtime_directory resolved_datasets_path"
    ),
    "backbone": "backbone_kwargs_path vae_params_path projection_path",
    "text_encoder": "encoder_path",
    "negative_embeddings": "negative_text_embeddings_path uncond_text_embeddings_path",
    "model_weights": "teacher_params_path experts_params_path params_path video_params_path",
    "unused_defaults": "text_embedding_manifest uncond_embedding_file",
}
_CATEGORY = {key: category for category, names in _FIELDS.items() for key in names.split()}
_TABLES = {
    "argus_step_tables_dir": ".data.argus_step_tables",
    "flora_step_tables_dir": ".data.flora_step_tables",
    "flora_step_goals_dir": ".data.flora_step_tables",
}
_GUIDE = {
    "workspace": ("runtime_path", "Set workspace and checkpoint locations for this run."),
    "cache": ("runtime_cache", "Rebuild caches from the selected sources."),
    "queue": ("runtime_path", "Isolate queues per run and verify producer and trainer compatibility."),
    "datasets": ("source_access_required", "Follow the source notes and verify episode and frame identity."),
    "geometry_and_filters": ("external_input", "Supply audited geometry, exclusion, timing and gripper files."),
    "captions_and_goals": ("external_input", "Match labels to included sources, episode IDs and camera clocks."),
    "mistakes": ("external_input", "Filter oversampling windows to the included datasets and eligible episodes."),
    "statistics": ("derive_or_recover", "Recover checkpoint statistics or compute them for a new training run."),
    "preprocessing": ("derive_or_recover", "Rebuild the catalog and host bundles from the selected mix."),
    "backbone": ("derive_or_recover", "Convert matching LTX weights and verify revision and output hashes."),
    "text_encoder": ("external_input", "Provide matching encoder weights and tokenizer."),
    "negative_embeddings": ("external_input", "Check the encoder, prompt, dimensions and dtype."),
    "model_weights": ("external_input", "Recover the exact initial or teacher weights and verify hashes."),
    "merged_checkpoint": ("external_input", "Supply a serving checkpoint with matching statistics and conventions."),
    "unused_defaults": ("inactive_default", "Filename only. No text embedding directory is active."),
}


def _flatten(value: Any, prefix: str, fields: dict[str, str]) -> None:
    """Use the parity snapshot format, including tags for empty containers and sorted set members."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields[f"{prefix}.__type__"] = type(value).__name__
        for field in dataclasses.fields(value):
            _flatten(getattr(value, field.name), f"{prefix}.{field.name}", fields)
    elif isinstance(value, (tuple, list)):
        fields[f"{prefix}.__len__"] = str(len(value))
        for index, item in enumerate(value):
            _flatten(item, f"{prefix}.{index}", fields)
    elif isinstance(value, dict):
        fields[f"{prefix}.__keys__"] = repr(sorted(map(str, value)))
        for key, item in value.items():
            _flatten(item, f"{prefix}[{key!r}]", fields)
    elif isinstance(value, (frozenset, set)):
        fields[prefix] = repr(sorted(map(repr, value)))
    elif isinstance(value, enum.Enum):
        fields[prefix] = f"{type(value).__name__}.{value.name}"
    else:
        fields[prefix] = re.sub(r" at 0x[0-9a-f]+", "", repr(value))


def _snapshot() -> Snapshot:
    from optimist.training.config.registry import _CONFIGS

    recipes: Snapshot = {}
    for config in _CONFIGS:
        recipes[config.name] = {}
        _flatten(config, "", recipes[config.name])
    return recipes


def _role(name: str) -> str:
    if "_serve" in name:
        return "serving"
    if "_producer" in name:
        return "producer"
    if "_compute_norm_stats" in name:
        return "statistics"
    return "training"


def _add(entries: Entries, path: str, category: str, **consumer: str) -> None:
    entry = entries.setdefault(path, {"category": category, "consumers": []})
    if entry["category"] != category:
        raise ValueError(f"Conflicting roles for {consumer['field']} in {consumer['recipe']}")
    entry["consumers"].append(consumer)


def _collect(name: str, fields: dict[str, str], direct: Entries, derived: Entries) -> None:
    if ast.literal_eval(fields[".name"]) != name:
        raise ValueError(f"Snapshot key disagrees with recipe name for {name}")
    for key, raw in sorted(fields.items()):
        if raw == "None" or key == ".freeze_filter" or ".fresh_expert_param_patterns." in key:
            continue
        if ".prompt_variant_free_dataset_prefixes." in key or (
            key.startswith(".policy_metadata[") and raw.startswith("'observation/")
        ):
            continue
        leaf = key.lstrip(".") if key.endswith(".root") else key.rsplit(".", 1)[-1]
        if leaf not in _CATEGORY:
            if "/" in raw or re.search(r"[.](jsonl?|csv|npy|npz|parquet|txt|bin|safetensors|pt)['\"]$", raw):
                raise ValueError(f"Unclassified path in {name} at {key}")
            continue
        path = ast.literal_eval(raw)
        if not isinstance(path, str) or not path:
            raise ValueError(f"Invalid path in {name} at {key}")
        category = _CATEGORY[leaf]
        if category == "model_weights" and path.endswith("/ltx25_backbone/params"):
            category = "backbone"
        if (
            category == "unused_defaults"
            and fields.get(key.rpartition(".")[0] + ".text_embeddings_dir", "None") != "None"
        ):
            raise ValueError(f"Classify active text embedding store in {name}")
        consumer = {"recipe": name, "field": key}
        if match := re.match(r"([.]data[.]sub_datasets[.]\d+)[.]", key):
            consumer["dataset_id"] = ast.literal_eval(fields[f"{match[1]}.factory.assets.asset_id"])
        _add(direct, path, category, **consumer)
        if category == "negative_embeddings":
            if not path.endswith(".npy"):
                raise ValueError(f"Expected an embedding .npy file in {name} at {key}")
            _add(derived, path.removesuffix(".npy") + ".mask.npy", category, **consumer)
        elif leaf in _TABLES:
            selector = _TABLES[leaf]
            for member in ast.literal_eval(fields[selector]):
                table = ast.literal_eval(member)
                _add(derived, f"{path.rstrip('/')}/{table}.npz", category, table=table, selector=selector, **consumer)
        elif leaf == "assets_dir":
            dataset = ast.literal_eval(fields[".data.assets.asset_id"])
            _add(derived, f"{path.rstrip('/')}/{dataset}/norm_stats.json", "statistics", **consumer)
            if _role(name) == "serving":
                if not path.endswith("/assets"):
                    raise ValueError(f"Unexpected serving asset layout in {name}")
                root = path.removesuffix("/assets")
                for suffix in ("params", "assets/pose_convention.json", "assets/token_position_convention.json"):
                    _add(derived, f"{root}/{suffix}", "merged_checkpoint", **consumer)


def _counts(entries: Entries) -> dict[str, dict[str, int]]:
    report = {}
    for category in {entry["category"] for entry in entries.values()}:
        group = [entry for entry in entries.values() if entry["category"] == category]
        refs = [ref for entry in group for ref in entry["consumers"]]
        report[category] = {"paths": len(group), "references": len(refs), "recipes": len({r["recipe"] for r in refs})}
    return report


def inventory(recipes: Snapshot) -> dict[str, Any]:
    """Include potential inputs and output destinations. No remote access or availability is implied."""
    if not recipes:
        raise ValueError("No recipes found. Check that MaxDiffusion is installed or supply a populated snapshot.")
    direct: Entries = {}
    derived: Entries = {}
    roles = {name: _role(name) for name in recipes}
    for name in sorted(recipes):
        _collect(name, recipes[name], direct, derived)
    paths = sorted(direct.keys() | derived.keys())
    gcs = [entry for path, entry in direct.items() if path.startswith("gs://")]
    return {
        "recipes": roles,
        "direct_paths": direct,
        "derived_paths": derived,
        "classification_by_category": {
            category: {"distribution": distribution, "remaining_work": work}
            for category, (distribution, work) in _GUIDE.items()
        },
        "summary": {
            "combined_paths_sha256": hashlib.sha256(json.dumps(paths, separators=(",", ":")).encode()).hexdigest(),
            "snapshot_sha256": hashlib.sha256(json.dumps(recipes, indent=0, sort_keys=True).encode()).hexdigest(),
            "combined_distinct_paths": len(paths),
            "combined_recipe_count": len(roles),
            "recipes": dict(Counter(roles.values())),
            "fields": sum(map(len, recipes.values())),
            "direct": _counts(direct),
            "derived": _counts(derived),
            "gcs_paths": len(gcs),
            "gcs_recipes": len({ref["recipe"] for entry in gcs for ref in entry["consumers"]}),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Read flattened JSON instead of loading the registry.")
    parser.add_argument("--output", type=Path, required=True, help="New private JSON report to create.")
    args = parser.parse_args()
    recipes = json.loads(args.snapshot.read_text()) if args.snapshot else _snapshot()
    report = inventory(recipes)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
