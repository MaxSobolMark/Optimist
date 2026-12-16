"""Bind the public expert recipes to one shared MolmoAct2 YAM workspace."""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from optimist.training import utils as _utils
from optimist.training import weight_loaders as _loaders
from optimist.training.config import data_config_utils as _data
from optimist.training.config.configs import ltx as _ltx
from optimist.training.config.delta import override
from optimist.training.config.train_config import TrainConfig
from optimist_data import molmo_yam_lerobot_dataset as _molmo
from optimist_data.data_configs import joint as _joint


def _location(name: str, default: Path) -> str:
    variable = f"OPTIMIST_MOLMO_{name}"
    path = os.environ.get(variable, str(default)).rstrip("/")
    if not Path(path).is_absolute() and not re.fullmatch(r"gs://[^/\s]+/[^/\s]\S*", path):
        raise ValueError(f"{variable} must be a shared absolute path or gs://bucket/prefix.")
    return path


def _plan(directory: Path) -> dict[str, str | None]:
    """Resolve one published epoch from the small runtime manifest, without reading the full catalog."""
    files = (
        {
            p.name
            for p in directory.iterdir()
            if p.name.startswith(("catalog-", "epoch-", "resolved-datasets-", "host-runtime-"))
        }
        if directory.exists()
        else set()
    )
    if not files:
        return {
            "rolling_fragment_catalog_path": None,
            "rolling_fragment_epoch_plan_path": None,
            "rolling_fragment_host_runtime_directory": None,
            "data.resolved_datasets_path": None,
        }
    runtimes = [directory / name for name in files if name.startswith("host-runtime-")]
    if len(runtimes) != 1 or not (runtimes[0] / "manifest.json").is_file():
        raise ValueError(f"Expected one complete Molmo plan in {directory}. Use a fresh workspace to rebuild.")
    runtime = runtimes[0]
    manifest = json.loads((runtime / "manifest.json").read_text())
    catalog_id, plan_id = manifest["catalog_id"], manifest["plan_id"]
    if not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in (catalog_id, plan_id)):
        raise ValueError(f"Invalid catalog or plan ID in {runtime}.")
    paths = _ltx.rolling_fragment_plan(str(directory), catalog_id, plan_id)
    paths["data.resolved_datasets_path"] = str(directory / f"resolved-datasets-{catalog_id}.json")
    expected = {Path(path).name for path in paths.values()}
    bundles = {f"process-{i:05d}.pickle" for i in range(64)}
    if (
        files != expected
        or manifest["epoch"] != 0
        or manifest["num_hosts"] != 64
        or {entry["filename"] for entry in manifest.get("files", [])} != bundles
        or not bundles.issubset(p.name for p in runtime.iterdir())
    ):
        raise ValueError(f"Expected one complete epoch-zero Molmo plan for 64 hosts in {directory}.")
    return paths


def apply(configs: tuple[TrainConfig, ...]) -> tuple[TrainConfig, ...]:
    """Scope the registry to fresh action and value experts and their preparation recipes."""
    root = Path(os.environ["OPTIMIST_MOLMO_ROOT"])
    if not root.is_absolute():
        raise ValueError("OPTIMIST_MOLMO_ROOT must be an absolute path shared by all hosts.")
    queue = _location("QUEUE", root / "queue")
    model = _location("MODEL", root / "model")
    ltx = _location("LTX", root / "ltx")
    dataset = _location("DATA", root / "molmo_yam")
    episodes = os.environ.get("OPTIMIST_MOLMO_EPISODES", "512")
    if not episodes.isdecimal() or not 1 <= int(episodes) <= 1024:
        raise ValueError("OPTIMIST_MOLMO_EPISODES must be an integer in [1, 1024].")

    # Split against the original metadata before restricting to the staged prefix. Explicit specs also
    # keep the ordinary statistics pass (which requests discovery on 'all') out of the holdout.
    if dataset.startswith("gs://"):
        _utils.validate_config_gcs_regions(dataset)
    (source,) = _molmo.discover_molmo_yam_specs(dataset, split="train", composite_videos=False)
    assert source.keep_episode_indices is not None
    limit = int(episodes)
    keep = tuple(index for index in source.keep_episode_indices if index < limit)
    if not keep:
        raise ValueError("The requested Molmo prefix has no training episodes.")
    source = dataclasses.replace(source, keep_episode_indices=keep)
    scratch = Path(tempfile.gettempdir()) / "optimist-molmo" / hashlib.sha256(str(root).encode()).hexdigest()[:16]
    base = _ltx.LTX25_OWN_MOTION_NOW_NEXT_NAME
    stats = f"{base}_compute_norm_stats"
    action = _ltx.LTX25_OWN_MOTION_PDD_NAME
    value = _ltx.LTX25_IQL_VALUE_EXPERTS_ON_PDD_NAME
    originals = {config.name: config for config in configs}
    plans = {kind: _plan(root / kind / "plan") for kind in ("action", "value")}
    selected = []
    for name in (base, stats, action, f"{action}_producer", value):
        config = originals[name]
        kind = "value" if name == value else "action"
        stats_dir = root / kind / "stats"
        factory = _data.select_lerobot_dataset_factory(config.data, "molmo_yam")
        factory = dataclasses.replace(
            factory, datasets=(source,), discover_root=None, discover_split="all", prompt_overrides=()
        )
        data = _data.narrow_lerobot_dataset_factory(config.data, factory)
        (sub,) = data.sub_datasets
        # The ordinary statistics twin caps discovery and thus has a different factory identity.
        plan = plans[kind].copy()
        if name == stats:
            plan["data.resolved_datasets_path"] = None
        fields = {
            "data.sub_datasets": (dataclasses.replace(sub, prompt_variants_path=None),),
            "data.assets.assets_dir": str(stats_dir),
            "data.online_text_encoder.encoder_path": f"{ltx}/ltx25_text_encoder",
            "data.online_text_encoder.projection_path": f"{ltx}/text_projection.npz",
            "model.backbone.backbone_kwargs_path": f"{ltx}/ltx25_backbone/metadata.json",
            "model.backbone.vae_params_path": f"{ltx}/ltx25_backbone/vae_params",
            "data.argus_step_tables_dir": None,
            "data.argus_step_tables": frozenset(),
            "data.argus_step_arm_prefix_tables": frozenset(),
            "data.flora_step_tables_dir": str(root / "labels/steps"),
            "data.flora_step_tables": frozenset({"molmo_yam"}),
            "data.flora_step_probability": 1.0,
            "data.flora_step_goals_dir": str(root / "labels/goals") if name == value else None,
            "rolling_fragment_dataset_balance.sub_dataset_weights": (1.0,),
            **plan,
        }
        if name not in (value, stats):
            fields["model.expert_history.state.scaling_path"] = str(stats_dir / "expert_proprio_stats.json")
        preparation = name in (base, stats)
        config = override(
            config,
            name=name,
            project_name="optimist",
            exp_name=None,
            wandb_enabled=False,
            num_workers=2,
            rolling_fragment_startup_timeout_seconds=1200,
            rolling_fragment_target_transitions=1024,
            rolling_fragment_low_transitions=512,
            rolling_fragment_emergency_transitions=256,
            rolling_fragment_cache_high_bytes=10 << 30,
            rolling_fragment_video_cache_bytes=5 << 30,
            rolling_fragment_mandatory_free_bytes=8 << 30,
            assets_base_dir=str(root / "assets"),
            checkpoint_base_dir=str(root / "checkpoints"),
            data_loader_dataset_cache_mirror=None,
            data_loader_dataset_cache_directory=str(scratch / name / "datasets"),
            data_loader_shared_array_directory=str(scratch / name / "arrays"),
            rolling_fragment_cache_root=str(scratch / name / "fragments")
            if plan.get("rolling_fragment_catalog_path")
            else None,
            latent_queue=None
            if preparation
            else dataclasses.replace(config.latent_queue, root=f"{queue}/{kind}", steps_per_bundle=4),
            weight_loader=_loaders.NoOpWeightLoader()
            if preparation
            else _loaders.ExpertWeightLoader(video_params_path=f"{model}/policy/99999/params", distilled=True),
            **fields,
        )
        if config.data.resolved_datasets_path is not None:
            _joint.read_resolved_datasets(config.data, config.data.resolved_datasets_path)
        selected.append(config)
    return tuple(selected)
