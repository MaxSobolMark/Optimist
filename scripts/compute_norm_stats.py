"""Compute and save (mean, std, q01, q99) normalization stats for a config's dataset.

The statistics that scale a joint video model's UMI proprio features are frozen by `compute_expert_proprio_stats.py`.
"""

from collections.abc import Mapping
import dataclasses
import logging
import pathlib

from etils import epath
import numpy as np
import tqdm
import tyro

import optimist.training.config as _config
import optimist_core.array_typing as at
import optimist_core.normalize as normalize
import optimist_core.transforms as transforms
import optimist_core.unified_state_action_spaces as _state_action_spaces
from optimist_data import lerobot_loader as _lerobot_loader
from optimist_data.data_config import ACTION_QUANTILE_SCALE_FLOOR

logger = logging.getLogger(__name__)


def stream_lerobot_norm_stats_batches(
    dataset,
    action_chunk_size: int,
    model_action_dim: int,
    model_state_dim: int | None,
    video_conditioning_action_horizon: int | None = None,
):
    """Yield action and optional video-conditioning action windows for each LeRobot episode.

    Reads parquets directly via ``BaseLeRobotRlDataset.iter_episodes_for_norm_stats``
    (no ``__getitem__``, no delta_timestamps, no video decode), performs
    sliding-window action chunking, and yields the whole episode at once.

    Actions are zero-padded to ``model_action_dim`` and state to ``model_state_dim``
    so the saved stats have the same trailing dim as the tensors the training-time
    `Normalize` step will see. The two may differ when the model carries a separate
    proprio dim. ``model_state_dim=None`` leaves state at the dataset's natural dim
    (used when the model drops proprio and nothing pads state to action_dim).

    The video-conditioning windows are constructed independently at their configured horizon.
    Their paired state is emitted separately because an episode can contain more policy-sized
    windows than full video-conditioning windows.
    """
    for state_per_frame, actions_per_frame in dataset.iter_episodes_for_norm_stats():
        assert state_per_frame.ndim == 2
        assert actions_per_frame.ndim == 2
        assert state_per_frame.shape[0] == actions_per_frame.shape[0]
        num_frames = state_per_frame.shape[0]
        if num_frames < action_chunk_size:
            continue
        num_chunks = num_frames - action_chunk_size + 1
        # Sliding window: chunk[t] = actions_per_frame[t : t + action_chunk_size].
        window_indices = np.arange(num_chunks)[:, None] + np.arange(action_chunk_size)[None, :]
        state_batch = state_per_frame[:num_chunks].astype(np.float32, copy=False)
        action_batch = actions_per_frame[window_indices].astype(np.float32, copy=False)
        if model_state_dim is not None:
            state_batch = transforms.pad_to_dim(state_batch, model_state_dim, axis=-1)
            assert state_batch.shape == (num_chunks, model_state_dim)
        action_batch = transforms.pad_to_dim(action_batch, model_action_dim, axis=-1)
        assert action_batch.shape == (num_chunks, action_chunk_size, model_action_dim)
        batch = {"state": state_batch, "actions": action_batch}
        if video_conditioning_action_horizon is not None and num_frames >= video_conditioning_action_horizon:
            num_video_chunks = num_frames - video_conditioning_action_horizon + 1
            video_window_indices = (
                np.arange(num_video_chunks)[:, None] + np.arange(video_conditioning_action_horizon)[None, :]
            )
            video_state_batch = state_per_frame[:num_video_chunks].astype(np.float32, copy=False)
            video_action_batch = actions_per_frame[video_window_indices].astype(np.float32, copy=False)
            if model_state_dim is not None:
                video_state_batch = transforms.pad_to_dim(video_state_batch, model_state_dim, axis=-1)
            video_action_batch = transforms.pad_to_dim(video_action_batch, model_action_dim, axis=-1)
            assert video_state_batch.shape == (num_video_chunks, state_batch.shape[-1])
            assert video_action_batch.shape == (
                num_video_chunks,
                video_conditioning_action_horizon,
                model_action_dim,
            )
            batch["video_conditioning_state"] = video_state_batch
            batch["video_conditioning_actions"] = video_action_batch
        yield batch


_STATS_FLUSH_FRAMES = 10_000


def _iter_buffered_batches(data_loader, flush_frames: int):
    """Concatenate consecutive loader batches until ~`flush_frames` are buffered.

    `compute_and_save_stats` updates running histograms separately for every
    action-horizon position. Buffering frames amortizes the fixed cost of those
    updates when a loader yields small batches.
    """
    buffered: dict[str, list[np.ndarray]] = {}
    buffered_frames = 0
    for batch in data_loader:
        actions = np.asarray(batch["actions"])
        if "state" in batch:
            state = np.asarray(batch["state"])
        elif "observation" in batch and "state" in batch["observation"]:
            state = np.asarray(batch["observation"]["state"])
        else:
            raise KeyError(f"Could not find state in batch. Available keys: {list(batch.keys())}")
        buffered.setdefault("state", []).append(state)
        buffered.setdefault("actions", []).append(actions)
        if "video_conditioning_actions" in batch:
            video_actions = np.asarray(batch["video_conditioning_actions"])
            video_state = np.asarray(batch.get("video_conditioning_state", state))
            if video_actions.shape[0] != video_state.shape[0]:
                raise ValueError(
                    "video_conditioning_actions and its reference state disagree on batch size: "
                    f"{video_actions.shape[0]} vs {video_state.shape[0]}."
                )
            buffered.setdefault("video_conditioning_state", []).append(video_state)
            buffered.setdefault("video_conditioning_actions", []).append(video_actions)
        buffered_frames += state.shape[0]
        if buffered_frames >= flush_frames:
            yield {key: np.concatenate(values, axis=0) for key, values in buffered.items()}
            buffered, buffered_frames = {}, 0
    if buffered_frames > 0:
        yield {key: np.concatenate(values, axis=0) for key, values in buffered.items()}


def _valid_entries(
    values: at.Float[np.ndarray, "*b dim"], spec: _state_action_spaces.StateActionSpaceSpec
) -> at.Bool[np.ndarray, "*b dim"]:
    """Which entries of `values` (last axis in `spec`'s layout, possibly zero-padded past it) count toward the stats.

    A dataset that records nothing for one arm streams that arm's dimensions as NaN, so an arm that is non-finite in
    every one of its dimensions of a row counts as absent there, and its entries are left out. Any other non-finite
    entry raises, so a NaN confined to part of an arm (e.g. a pose without its gripper opening) stops the computation.
    """
    valid = np.isfinite(values)
    if valid.all():
        return valid
    absent = np.zeros_like(valid)
    for arm in _state_action_spaces.ARMS:
        arm_dims = np.zeros(values.shape[-1], dtype=bool)
        arm_dims[: spec.total_dim] = spec.arm_dimension_mask(arm)
        arm_absent = (~valid[..., arm_dims]).all(axis=-1, keepdims=True)
        absent |= arm_absent & arm_dims
    if num_stray := int((~valid & ~absent).sum()):
        raise ValueError(f"{num_stray} non-finite entries outside a wholly absent arm in the norm-stats stream.")
    return valid


def _update_per_position_stats(
    running_stats: list[normalize.RunningStats] | None,
    values: at.Float[np.ndarray, "b horizon dim"],
    spec: _state_action_spaces.StateActionSpaceSpec,
) -> list[normalize.RunningStats]:
    horizon = values.shape[1]
    if running_stats is None:
        running_stats = [normalize.RunningStats() for _ in range(horizon)]
    elif len(running_stats) != horizon:
        raise ValueError(f"Action horizon changed while computing stats: {len(running_stats)} -> {horizon}.")
    valid = _valid_entries(values, spec)
    for horizon_index, position_stats in enumerate(running_stats):
        position_stats.update(values[:, horizon_index, :], valid[:, horizon_index, :])
    return running_stats


def _stack_per_position_stats(running_stats: list[normalize.RunningStats]) -> normalize.NormStats:
    per_position_stats = [position_stats.get_statistics() for position_stats in running_stats]
    return normalize.NormStats(
        mean=np.stack([position_stats.mean for position_stats in per_position_stats], axis=0),
        std=np.stack([position_stats.std for position_stats in per_position_stats], axis=0),
        q01=(
            np.stack([position_stats.q01 for position_stats in per_position_stats], axis=0)
            if per_position_stats[0].q01 is not None
            else None
        ),
        q99=(
            np.stack([position_stats.q99 for position_stats in per_position_stats], axis=0)
            if per_position_stats[0].q99 is not None
            else None
        ),
    )


def compute_and_save_stats(
    data_loader,
    output_path: epath.Path | pathlib.Path | str,
    *,
    action_space_spec: _state_action_spaces.StateActionSpaceSpec,
    state_space_spec: _state_action_spaces.StateActionSpaceSpec | None = None,
    video_conditioning_action_horizon: int | None = None,
    max_frames: int | None = None,
    state_stats: normalize.NormStats | None = None,
) -> None:
    """Compute normalization statistics from a data loader and save to output path.

    Args:
        data_loader: Data loader to iterate over.
        output_path: Directory in which to save `norm_stats.json`.
        action_space_spec: Action-space spec describing per-dim interpolation type and
            chunk_delta flags. Chunk-wise delta stats are computed for dims with
            chunk_delta=True; stats are still computed for ALL dims.
        state_space_spec: State-space spec used to align semantic state groups with
            action groups. If None, `action_space_spec` also describes the state.
        video_conditioning_action_horizon: Required length of dedicated video-conditioning
            statistics. None means the config does not condition video on a separate action window.
        max_frames: Stop after processing the buffered batch that reaches this frame
            threshold. If None, process all data.
        state_stats: Saved as the state statistics in place of the streamed state's, for loaders whose streamed
            state is the chunk-delta reference rather than the state the model reads.
    """
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}

    # Per-position stats (one RunningStats per horizon position) — the distribution of
    # chunk-wise deltas varies by position in the chunk. Populated on the first batch
    # once the horizon is known.
    chunk_delta_stats: list[normalize.RunningStats] | None = None
    video_action_stats: list[normalize.RunningStats] | None = None
    video_chunk_delta_stats: list[normalize.RunningStats] | None = None

    frames_processed = 0
    for batch in tqdm.tqdm(_iter_buffered_batches(data_loader, _STATS_FLUSH_FRAMES), desc="Computing stats"):
        state = batch["state"]
        actions = batch["actions"]
        assert actions.ndim == 3, f"expected actions shape (batch, horizon, action_dim), got {actions.shape}"
        assert state.ndim == 2, f"expected state shape (batch, state_dim), got {state.shape}"
        assert actions.shape[0] == state.shape[0], (
            f"actions and state batch sizes disagree: {actions.shape[0]} vs {state.shape[0]}"
        )

        stats["state"].update(state, _valid_entries(state, state_space_spec or action_space_spec))
        stats["actions"].update(actions, _valid_entries(actions, action_space_spec))

        delta_actions = transforms.chunk_wise_delta_actions(actions, state, action_space_spec, state_space_spec)

        chunk_delta_stats = _update_per_position_stats(chunk_delta_stats, delta_actions, action_space_spec)

        if "video_conditioning_actions" in batch:
            video_actions = batch["video_conditioning_actions"]
            video_state = batch["video_conditioning_state"]
            assert video_actions.ndim == 3, (
                f"expected video_conditioning_actions shape (batch, horizon, action_dim), got {video_actions.shape}"
            )
            assert video_state.ndim == 2, (
                f"expected video_conditioning_state shape (batch, state_dim), got {video_state.shape}"
            )
            video_delta_actions = transforms.chunk_wise_delta_actions(
                video_actions, video_state, action_space_spec, state_space_spec
            )
            video_action_stats = _update_per_position_stats(video_action_stats, video_actions, action_space_spec)
            video_chunk_delta_stats = _update_per_position_stats(
                video_chunk_delta_stats, video_delta_actions, action_space_spec
            )

        frames_processed += actions.shape[0]
        if max_frames is not None and frames_processed >= max_frames:
            break

    assert chunk_delta_stats is not None, "data_loader yielded no batches"
    norm_stats = {key: stat.get_statistics() for key, stat in stats.items()}
    if state_stats is not None:
        norm_stats["state"] = state_stats

    norm_stats["actions_chunk_delta"] = _stack_per_position_stats(chunk_delta_stats)
    if video_conditioning_action_horizon is not None and video_action_stats is None:
        raise ValueError(
            "No full video-conditioning action windows were available for normalization statistics "
            f"at horizon {video_conditioning_action_horizon}."
        )
    if video_action_stats is not None:
        assert video_chunk_delta_stats is not None
        if (
            video_conditioning_action_horizon is not None
            and len(video_action_stats) != video_conditioning_action_horizon
        ):
            raise ValueError(
                "Computed video-conditioning normalization horizon does not match the config: "
                f"{len(video_action_stats)} vs {video_conditioning_action_horizon}."
            )
        norm_stats["video_conditioning_actions"] = _stack_per_position_stats(video_action_stats)
        norm_stats["video_conditioning_actions_chunk_delta"] = _stack_per_position_stats(video_chunk_delta_stats)

    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)
    print(scale_floor_report(norm_stats))


def scale_floor_report(
    norm_stats: Mapping[str, normalize.NormStats], scale_floor: float = ACTION_QUANTILE_SCALE_FLOOR
) -> str:
    """The dimensions of each statistic whose half q01-to-q99 range is below `scale_floor`.

    The quantile normalization scheme divides such a dimension by the floor instead of by its range, so a config
    that adopts it should know which dimensions it flattens: a constant dimension, or a gripper that barely moves.
    The per-position statistics (`actions_chunk_delta`) are listed per step.
    """
    lines = [f"Dimensions whose half q01-to-q99 range is below the quantile scale floor {scale_floor}:"]
    for key, stats in sorted(norm_stats.items()):
        assert stats.q01 is not None
        assert stats.q99 is not None
        below_floor = (np.asarray(stats.q99) - np.asarray(stats.q01)) / 2.0 < scale_floor
        if below_floor.ndim == 1:
            if dimensions := np.flatnonzero(below_floor).tolist():
                lines.append(f"  {key}: dims {dimensions}")
            continue
        for step, step_below_floor in enumerate(below_floor):
            if dimensions := np.flatnonzero(step_below_floor).tolist():
                lines.append(f"  {key} step {step}: dims {dimensions}")
    if len(lines) == 1:
        lines.append("  none")
    return "\n".join(lines)


def _statistics_sources(data: _config.DataConfigFactory) -> _config.DataConfigFactory:
    """Leave video-only sources without reliable poses out of joint state and action statistics."""
    if not isinstance(data, _config.JointLeRobotDataConfig):
        return data

    # Filter before discovery. Some video sources record gripper openings without poses, which
    # would otherwise look like corrupt partial arms. Keep checking every retained source strictly.
    sources = []
    for sub in data.sub_datasets:
        if sub.factory.keeps_windows_without_actions():
            logger.warning("Excluding %s from pose statistics only: no reliable arm poses.", sub.factory.repo_id)
        else:
            sources.append(sub)

    if not sources:
        raise ValueError("No joint sources with arm poses remain for normalization statistics.")
    if len(sources) == len(data.sub_datasets):
        return data
    if data.resolved_datasets_path is not None:
        raise ValueError(
            "The training manifest includes video-only sources. Set data.resolved_datasets_path=None "
            "before computing statistics so the remaining sources can be discovered."
        )
    return dataclasses.replace(data, sub_datasets=tuple(sources))


def main(
    config_name: str,
    max_frames: int | None = None,
    *,
    output_dir: str | None = None,
    discover_root: str | None = None,
) -> None:
    """Compute normalization statistics for a config.

    Args:
        config_name: Name of the config to compute stats for.
        max_frames: Stop after the buffered batch that reaches this frame threshold
            (None = use all).
        output_dir: Override the aggregate output root, local or `gs://`. The child directory
            is selected from the configured dataset ID.
        discover_root: Override `config.data.discover_root` to point at a local mirror
            of the LeRobot dataset when the config's default path isn't reachable from
            this machine.
    """
    config = _config.get_config(config_name)
    factory = _config.with_discover_split(_statistics_sources(config.data), "all")
    if discover_root is not None:
        if not hasattr(factory, "discover_root"):
            raise ValueError(
                f"Config {config_name!r} data config {type(factory).__name__} does not have a "
                "`discover_root` field; the --discover-root override is not applicable."
            )
        factory = dataclasses.replace(factory, discover_root=discover_root)
    transform_model_config = config.model
    data_config = factory.create(config.assets_dirs, transform_model_config, load_norm_stats=False)
    if data_config.lerobot_dataset_class is None:
        raise ValueError(f"Config {config_name!r} has no LeRobot dataset to compute statistics over.")

    action_space_spec = data_config.action_space_spec
    state_space_spec = data_config.state_space_spec
    if action_space_spec is None:
        raise ValueError(f"Config {config_name!r} has no action_space_spec; compute_norm_stats requires one.")

    state_stats = None
    if data_config.chunk_delta_reference:
        if config.expert_proprio_stats_norm_stats_path is None:
            raise ValueError(
                f"Config {config_name!r} streams its chunk-delta reference in place of the state, so its state "
                "statistics must come from the normalization statistics its experts' proprio statistics were frozen "
                "beside (expert_proprio_stats_norm_stats_path)."
            )
        state_stats = normalize.load(epath.Path(config.expert_proprio_stats_norm_stats_path).parent)["state"]
        # The reference is laid out like the actions, so it is padded and grouped like them.
        state_space_spec = action_space_spec

    action_horizon = config.model.action_horizon
    # The stats iterator includes motionless chunks, so a training filter, top-level or on a joint config's
    # sub-datasets, would only add unused work: building one runs every episode through the dataset's projection.
    data_config = dataclasses.replace(
        data_config,
        static_clip_filter=None,
        lerobot_sub_data_configs=(
            None
            if data_config.lerobot_sub_data_configs is None
            else tuple(
                dataclasses.replace(sub_data_config, static_clip_filter=None)
                for sub_data_config in data_config.lerobot_sub_data_configs
            )
        ),
    )
    dataset = _lerobot_loader.create_lerobot_rl_dataset(data_config, action_horizon, include_images=False)
    # Saved state stats must match the state width training's `Normalize` sees: the action width for a
    # chunk-delta reference, otherwise the proprio width, which is NOT action_dim in general (e.g. the 16D
    # bimanual state vs the 22D action). proprio_dim=None (model drops proprio) leaves state unpadded.
    proprio_dim = getattr(transform_model_config, "proprio_dim", None)
    model_state_dim = transform_model_config.action_dim if data_config.chunk_delta_reference else proprio_dim
    data_loader = stream_lerobot_norm_stats_batches(
        dataset,
        action_horizon,
        transform_model_config.action_dim,
        model_state_dim,
        video_conditioning_action_horizon=data_config.video_conditioning_action_horizon,
    )
    output_id = data_config.repo_id or data_config.asset_id

    # epath rather than pathlib: pathlib collapses "gs://" to "gs:/".
    output_root = epath.Path(output_dir) if output_dir is not None else config.assets_dirs
    output_path = output_root / output_id
    compute_and_save_stats(
        data_loader,
        output_path,
        max_frames=max_frames,
        action_space_spec=action_space_spec,
        state_space_spec=state_space_spec,
        video_conditioning_action_horizon=data_config.video_conditioning_action_horizon,
        state_stats=state_stats,
    )


if __name__ == "__main__":
    tyro.cli(main)
