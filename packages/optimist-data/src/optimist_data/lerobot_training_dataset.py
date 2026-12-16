"""LeRobot training readers using the v2.1 dataset API.

Serving shares the data contracts and the storage helpers but does not construct these readers.
Keeping the subclasses here lets inference load alongside newer LeRobot installations.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from etils import epath
import lerobot.common.datasets.lerobot_dataset as _ld
from lerobot.common.datasets.utils import check_version_compatibility
from lerobot.common.datasets.utils import hf_transform_to_torch
import numpy as np
import torch.utils.data

import optimist_core.array_typing as at
import optimist_core.image_view_config as image_view_config
import optimist_data.lerobot_asset_provider as lerobot_asset_provider
import optimist_data.lerobot_dataset_gcs_utils as _gcs
from optimist_data.lerobot_dataset_gcs_utils import AspectPreservingDecodeSize
from optimist_data.lerobot_dataset_gcs_utils import DecodeSize
from optimist_data.lerobot_dataset_gcs_utils import EpisodeDisplayShapes
from optimist_data.lerobot_dataset_gcs_utils import LazyHfDataset


class FastLeRobotDatasetMetadata(_ld.LeRobotDatasetMetadata):
    """LeRobotDatasetMetadata variant that skips per-episode stats loading.

    Upstream `load_metadata` reads `meta/episodes_stats.jsonl` (MB-scale per
    dataset; hundreds of MB total from GCS for our RoboCOIN mix) and runs
    `aggregate_stats` over every per-episode stats dict. We never use
    `self.stats` or `self.episodes_stats` — our normalization stats come
    from a separate precomputed JSON.

    Also accepts `select_video_keys` (full `observation.images.<cam>` names) to
    filter `video_keys` / `camera_keys`. Required for datasets like AgiBot that
    declare more video features in `info.json` than we use at training time —
    upstream `LeRobotDataset.__getitem__` queries the current frame of every
    declared video feature regardless of `delta_timestamps`, so an extra
    feature (especially one whose mp4s were deleted, e.g. AgiBot's head_depth)
    crashes the loader.
    """

    _select_video_keys: frozenset[str] | None = None

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        revision: str | None = None,
        *,
        force_cache_sync: bool = False,
        select_video_keys: tuple[str, ...] | None = None,
    ) -> None:
        if root is not None and _gcs.is_gcs_path(root):
            if force_cache_sync:
                raise ValueError("force_cache_sync is not supported for a gs:// dataset root.")
            self.repo_id = repo_id
            self.revision = revision or _ld.CODEBASE_VERSION
            self.root = epath.Path(root)
            self.load_metadata()
        else:
            super().__init__(repo_id, root, revision, force_cache_sync=force_cache_sync)
        # The class-level `_select_video_keys = None` default keeps `video_keys`/`camera_keys`
        # unfiltered during metadata loading; set the real allowlist afterward.
        self._select_video_keys = frozenset(select_video_keys) if select_video_keys is not None else None

    def load_metadata(self) -> None:
        self.info = _gcs.read_dataset_info(self.repo_id, self.root)
        if self.is_v3:
            # v3.0 episode/task metadata is parquet (no episodes.jsonl/tasks.jsonl), and
            # `check_version_compatibility` (pinned to v2.1) would reject it.
            self.tasks, self.task_to_task_index = _gcs.read_v3_tasks_meta(self.root)
            self.episodes = _gcs.read_v3_episodes_meta(self.root)
        else:
            check_version_compatibility(self.repo_id, self._version, _ld.CODEBASE_VERSION)
            self.tasks, self.task_to_task_index = _gcs.read_v2_tasks_meta(self.root)
            self.episodes = _gcs.read_v2_episodes_meta(self.root)
        self.episodes_stats = {}  # type: ignore[assignment]
        self.stats = {}

    @property
    def is_v3(self) -> bool:
        """True for LeRobot v3.0+ datasets (many episodes packed per data/video file)."""
        return self._version.major >= 3

    def get_data_file_path(self, ep_index: int) -> Path:
        if not self.is_v3:
            return super().get_data_file_path(ep_index)
        record = self.episodes[int(ep_index)]
        return Path(self.data_path.format(chunk_index=record["data/chunk_index"], file_index=record["data/file_index"]))

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        if not self.is_v3:
            return super().get_video_file_path(ep_index, vid_key)
        record = self.episodes[int(ep_index)]
        return Path(
            self.video_path.format(
                video_key=vid_key,
                chunk_index=record[f"videos/{vid_key}/chunk_index"],
                file_index=record[f"videos/{vid_key}/file_index"],
            )
        )

    def video_from_timestamp(self, ep_index: int, vid_key: str) -> float:
        """Start time (seconds) of `ep_index` inside its (shared, for v3) video file; 0.0 for v2.1."""
        if not self.is_v3:
            return 0.0
        return float(self.episodes[int(ep_index)][f"videos/{vid_key}/from_timestamp"])

    @property
    def video_keys(self) -> list[str]:
        keys = super().video_keys
        if self._select_video_keys is None:
            return keys
        return [k for k in keys if k in self._select_video_keys]

    @property
    def camera_keys(self) -> list[str]:
        keys = super().camera_keys
        if self._select_video_keys is None:
            return keys
        return [k for k in keys if k in self._select_video_keys]


class FastLeRobotDataset(_ld.LeRobotDataset):
    """LeRobotDataset variant that skips upstream's GCS hot spots in __init__.

    Replicates the upstream `__init__` body minus:

      * The `assert all((self.root / fpath).is_file() for fpath in
        self.get_episodes_file_paths())` file-existence check, which `stat()`s
        every parquet/video file during initialization.
        Missing files surface at first parquet read with the path in the
        error message.
      * The post-load timestamp validator
        (`check_timestamps_sync(torch.stack(self.hf_dataset["timestamp"])...)`)
        which would force `LazyHfDataset` to do a full-column scan over every
        parquet for a check the data already passed at write time.

    Also overrides `load_hf_dataset` to construct a `LazyHfDataset` directly
    from `self.meta.episodes` (file list + per-episode lengths already in
    memory), skipping `datasets.load_dataset("parquet", ...)`'s footer scan.

    `self.meta` is constructed as `FastLeRobotDatasetMetadata` so the
    metadata-side skips also apply.

    Native ``gs://`` roots are supported. Parquet reads use PyArrow's GCS filesystem; a video is
    decoded only once the active asset provider (e.g. the rolling-fragment cache) resolves it to a
    local copy.

    Optionally accepts `decode_resize_hw=(H, W)`, with which `_query_videos` constructs each
    `torchcodec.VideoDecoder` with `transforms=[Resize(size=(H, W))]`. A mapping from video key to
    a size sizes each camera on its own and must name every decoded video key. A size may be an
    `AspectPreservingDecodeSize`, which resolves to a shape at the camera's display aspect ratio: from
    `episode_display_shapes` when given, otherwise from the video's own header. The resize then
    happens inside the FFmpeg/swscale pipeline in C/SIMD before the decoder allocates output
    buffers — for 1280x720 sources downsampled to a 192x384 tile this is
    ~7x fewer pixels of work per frame, and makes any post-decode resize
    a no-op.

    `video_delay_seconds` maps an episode index to how late that episode's videos show what its parquet rows record.
    The `delta_timestamps` windows of every non-video key are then gathered that many rows earlier, clamped to the
    episode, so the video frame of row `t` is paired with windows taken around row `t - delay`; columns read only from
    the current row are not moved. `video_delay_frames` holds the delay of each episode position in frames.
    """

    meta: FastLeRobotDatasetMetadata

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        video_backend: str | None = None,
        decode_resize_hw: DecodeSize | Mapping[str, DecodeSize] | None = None,
        parquet_columns: list[str] | None = None,
        select_video_keys: tuple[str, ...] | None = None,
        episode_display_shapes: EpisodeDisplayShapes | None = None,
        video_delay_seconds: Callable[[int], float] | None = None,
    ) -> None:
        torch.utils.data.Dataset.__init__(self)
        self.repo_id = repo_id
        resolved_root = root if root is not None else _ld.HF_LEROBOT_HOME / repo_id
        remote_root = _gcs.is_gcs_path(resolved_root)
        self.root = epath.Path(resolved_root) if remote_root else Path(resolved_root)
        self.image_transforms = None
        self.delta_timestamps = delta_timestamps
        self.episodes = None
        self.tolerance_s = tolerance_s
        self.revision = _ld.CODEBASE_VERSION
        self.video_backend = video_backend or _ld.get_safe_default_codec()
        self.delta_indices = None
        self.image_writer = None
        self.episode_buffer = None
        self._decode_resize_hw = decode_resize_hw
        self._episode_display_shapes = episode_display_shapes
        self._video_display_shapes: dict[str, tuple[float, float]] = {}
        self._parquet_columns = list(parquet_columns) if parquet_columns is not None else None
        if not remote_root:
            self.root.mkdir(exist_ok=True, parents=True)

        # Restrict `meta.video_keys` (and `camera_keys`) to this allowlist so upstream
        # `LeRobotDataset._get_query_timestamps` doesn't try to load current-frame data from
        # videos we never use. Necessary for AgiBot whose `info.json` declares head_depth +
        # fisheye cameras we drop.
        self.meta = FastLeRobotDatasetMetadata(
            self.repo_id, self.root, self.revision, select_video_keys=select_video_keys
        )
        self.hf_dataset = self.load_hf_dataset()
        self.episode_data_index = _ld.get_episode_data_index(self.meta.episodes, self.episodes)
        # `get_episode_data_index` returns torch tensors, so materialize an OWNED, contiguous numpy
        # array: a zero-copy `np.asarray` view aliases the tensor's storage and does not survive
        # pickling into `spawn` DataLoader workers, silently shifting the positional lookup.
        self._positional_episode_starts = np.array(self.episode_data_index["from"], dtype=np.int64)
        self._positional_episode_ends = np.array(self.episode_data_index["to"], dtype=np.int64)
        # Episode positions follow `load_hf_dataset`'s order of the sorted episode indices.
        self.video_delay_frames: at.Int[np.ndarray, " episodes"] | None = None
        if video_delay_seconds is not None:
            self.video_delay_frames = np.array(
                [round(video_delay_seconds(int(episode)) * self.fps) for episode in sorted(self.meta.episodes)],
                dtype=np.int64,
            )

        if self.delta_timestamps is not None:
            _ld.check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = _ld.get_delta_indices(self.delta_timestamps, self.fps)

    def _get_query_indices(self, idx: int, ep_idx: int) -> tuple[dict[str, list[int]], dict[str, torch.Tensor]]:
        """Clamp delta_timestamps queries to the current episode, keyed by POSITIONAL episode index.

        Upstream `LeRobotDataset.__getitem__` passes ``ep_idx = item["episode_index"]`` (the FIELD
        index) and uses it to index ``episode_data_index``, whose ``from``/``to`` arrays are POSITIONAL
        (0..num_episodes-1 over sorted episodes). The two coincide only for a contiguous dataset; for one
        whose episode indices have gaps (e.g. ABC-130k, missing 43785/43798/76396) the field index runs
        ahead of the positional rank, so the clamp would target a *different, later* episode's row range.
        That silently returns the wrong episode's frames or raises ``FileNotFoundError``. Recover
        the positional episode from the row index (what ``episode_data_index`` is actually keyed on) instead.

        Parquet-column windows are moved `video_delay_frames` rows earlier before the clamp.
        """
        positional_ep_idx = int(np.searchsorted(self._positional_episode_ends, idx, side="right"))
        query_indices, padding = super()._get_query_indices(idx, positional_ep_idx)
        if self.video_delay_frames is None:
            return query_indices, padding
        delay = int(self.video_delay_frames[positional_ep_idx])
        episode_start = int(self._positional_episode_starts[positional_ep_idx])
        episode_end = int(self._positional_episode_ends[positional_ep_idx])
        for key, deltas in self.delta_indices.items():
            if key in self.meta.video_keys:
                continue
            rows = [idx + delta - delay for delta in deltas]
            query_indices[key] = [min(max(row, episode_start), episode_end - 1) for row in rows]
            padding[f"{key}_is_pad"] = torch.BoolTensor([row < episode_start or row >= episode_end for row in rows])
        return query_indices, padding

    def _get_query_timestamps(
        self, current_ts: float, query_indices: dict[str, list[int]] | None = None
    ) -> dict[str, list[float]]:
        """Address each queried video frame by its row's position in the episode, at the dataset fps.

        An episode's video holds one frame per parquet row at the dataset fps, but some datasets record
        wall-clock capture times in the `timestamp` column (ABC-130k's drift by up to ~1% from the frame
        grid), so looking frames up by `timestamp` returns the wrong ones. Keys without query indices
        keep upstream's lookup of the current row's `timestamp`.
        """
        query_timestamps = {}
        for key in self.meta.video_keys:
            if query_indices is not None and key in query_indices:
                rows = np.asarray(query_indices[key], dtype=np.int64)
                positional_episodes = np.searchsorted(self._positional_episode_ends, rows, side="right")
                frame_positions = rows - self._positional_episode_starts[positional_episodes]
                query_timestamps[key] = (frame_positions / self.fps).tolist()
            else:
                query_timestamps[key] = [current_ts]
        return query_timestamps

    def _video_decode_shape(
        self, video_key: str, episode_index: int, source_path: str, video_path: str
    ) -> tuple[int, int] | None:
        """The (height, width) to decode `video_key`'s video of episode `episode_index` at.

        `source_path` is the video's path under the dataset root and `video_path` the local copy to probe.
        """
        if isinstance(self._decode_resize_hw, Mapping):
            if video_key not in self._decode_resize_hw:
                raise KeyError(
                    f"decode_resize_hw sizes {sorted(self._decode_resize_hw)} but not the decoded video {video_key!r}."
                )
            decode_size = self._decode_resize_hw[video_key]
        else:
            decode_size = self._decode_resize_hw
        if not isinstance(decode_size, AspectPreservingDecodeSize):
            return decode_size
        if self._episode_display_shapes is not None:
            display_shape = self._episode_display_shapes.shape(video_key, episode_index)
        else:
            if source_path not in self._video_display_shapes:
                self._video_display_shapes[source_path] = _gcs.video_display_shape(video_path)
            display_shape = self._video_display_shapes[source_path]
        return image_view_config.aspect_preserving_decode_shape(display_shape, decode_size.min_box_shape)

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Decode LeRobot camera frames with caching, optional resizing, and v3 routing.

        Mirrors upstream's nearest-frame lookup and tolerance check, with three additions:
          * Reuses decoders by path and output geometry instead of opening one per frame.
          * `transforms=[Resize(size=(target_h, target_w))]` when `decode_resize_hw` is set —
            the resize happens inside the FFmpeg/swscale pipeline before output buffers are
            allocated (~7x fewer pixels per frame for large sources).
          * For v3.0 datasets, query timestamps are episode-relative but the shared mp4's pts
            run file-relative across all its episodes, so each is shifted by the episode's
            `from_timestamp` before frame lookup (and for the tolerance check, which compares
            against the decoder's file-relative pts).

        Non-torchcodec backends retain the upstream implementation.
        """
        if self.video_backend != "torchcodec":
            return super()._query_videos(query_timestamps, ep_idx)

        item: dict[str, torch.Tensor] = {}
        for vid_key, query_ts in query_timestamps.items():
            # Routed through the asset provider like the parquet reads in `_open_pq`, so a provider
            # sees every source file a sample touches rather than only its tabular half.
            source_path = str(self.root / self.meta.get_video_file_path(ep_idx, vid_key))
            video_path = lerobot_asset_provider.resolve_path(source_path)
            if _gcs.is_gcs_path(video_path):
                raise ValueError(
                    f"Cannot decode remote video {video_path}: videos under a gs:// root must be staged locally "
                    "by an asset provider such as the rolling-fragment cache."
                )
            decoder = _gcs.get_video_decoder(
                video_path, decode_resize_hw=self._video_decode_shape(vid_key, ep_idx, source_path, video_path)
            )
            average_fps = decoder.metadata.average_fps
            # Episode-relative query timestamps → file-relative (offset 0.0 for v2.1, where
            # the episode is the whole file).
            from_timestamp = self.meta.video_from_timestamp(ep_idx, vid_key)
            decode_ts = [from_timestamp + ts for ts in query_ts]
            frame_indices = [round(ts * average_fps) for ts in decode_ts]
            frames_batch = decoder.get_frames_at(indices=frame_indices)
            loaded_frames = list(frames_batch.data)
            # In float64: float32 resolves about 0.1 ms only up to 17 minutes into a file, and a v3 file
            # that packs many episodes runs for hours.
            loaded_ts = torch.tensor([pts.item() for pts in frames_batch.pts_seconds], dtype=torch.float64)
            decode_ts_tensor = torch.tensor(decode_ts, dtype=torch.float64)
            dist = torch.cdist(decode_ts_tensor[:, None], loaded_ts[:, None], p=1)
            nearest_dist, nearest_frame_idx = dist.min(1)
            within_tol = nearest_dist < self.tolerance_s
            assert within_tol.all(), (
                f"One or several query timestamps unexpectedly violate the tolerance "
                f"({nearest_dist[~within_tol]} > tolerance_s={self.tolerance_s}).\n"
                f"queried timestamps: {decode_ts_tensor}\nloaded timestamps: {loaded_ts}\nvideo: {video_path}"
            )
            closest = [loaded_frames[i] for i in nearest_frame_idx.tolist()]
            # Match upstream `decode_video_frames_torchcodec`: convert uint8
            # [T, C, H, W] → float32 [0, 1] before squeezing the batch axis.
            frames = torch.stack(closest).type(torch.float32) / 255
            item[vid_key] = frames.squeeze(0)
        return item

    def load_hf_dataset(self) -> LazyHfDataset:
        # Fall back to the actual present episode indices (not range(total_episodes)): a dataset whose
        # episode indices have gaps — e.g. ABC-130k, where a few episodes failed to convert — has
        # total_episodes < max_index + 1, so range() would reference missing indices and KeyError below.
        episode_indices = list(self.episodes) if self.episodes is not None else sorted(self.meta.episodes)
        files = [str(self.root / self.meta.get_data_file_path(ep)) for ep in episode_indices]
        # `self.meta.episodes` is `dict[ep_index, episode_record]`. Per-episode
        # `length` builds the cumulative episode → row-range map exposed as
        # `ep_from` / `ep_to`.
        lengths = np.asarray([int(self.meta.episodes[int(ep)]["length"]) for ep in episode_indices], dtype=np.int64)
        ep_to = np.cumsum(lengths)
        ep_from = np.concatenate([[0], ep_to[:-1]])
        # v3 packs many episodes per parquet, so `files[episode_position]` is a shared path; an
        # episode's rows start partway in, offset by the earlier episodes in the same file.
        # (None → zeros for v2.1.)
        in_file_start_row = None
        if self.meta.is_v3:
            in_file_start_row = np.zeros(len(episode_indices), dtype=np.int64)
            first_global_in_file: dict[str, int] = {}
            for episode_position, path in enumerate(files):
                first_global_in_file.setdefault(path, int(ep_from[episode_position]))
                in_file_start_row[episode_position] = int(ep_from[episode_position]) - first_global_in_file[path]
        lazy_dataset = LazyHfDataset(
            files=files,
            ep_from=ep_from,
            ep_to=ep_to,
            parquet_columns=self._parquet_columns,
            in_file_start_row=in_file_start_row,
        )
        # Match upstream's `load_hf_dataset` which sets the same transform —
        # anything that does `dataset[idx]["state"]` and treats the value as
        # a tensor relies on this.
        lazy_dataset.set_transform(hf_transform_to_torch)
        return lazy_dataset
