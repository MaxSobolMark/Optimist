from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import flax.traverse_util as traverse_util
import jax
import ml_dtypes
import numpy as np

from optimist_client import image_tools
from optimist_core import array_typing as at
from optimist_core.normalize import NormStats
from optimist_core.normalize import quantile_midpoint_scaling

if TYPE_CHECKING:
    from scipy.spatial.transform import Rotation

    import optimist_core.unified_state_action_spaces as _state_action_spaces


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: at.PyTree) -> at.PyTree:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


@dataclasses.dataclass(frozen=True)
class Group:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: Sequence[DataTransformFn] = ()

    # Transforms that are applied to the model output data.
    outputs: Sequence[DataTransformFn] = ()

    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))


@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: at.PyTree) -> at.PyTree:
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }
    """

    structure: at.PyTree[str]

    def __call__(self, data: at.PyTree) -> at.PyTree:
        flat_item = flatten_dict(data)
        return jax.tree.map(lambda k: flat_item[k], self.structure)


@dataclasses.dataclass(frozen=True)
class InjectDefaultPrompt(DataTransformFn):
    prompt: str | None

    def __call__(self, data: at.PyTree) -> at.PyTree:
        if self.prompt is not None and "prompt" not in data:
            data["prompt"] = np.asarray(self.prompt)
        return data


@dataclasses.dataclass(frozen=True)
class ValueLossMaskByDatasetPrefix(DataTransformFn):
    """Mark samples from selected dataset namespaces as ineligible for value learning."""

    excluded_prefixes: tuple[str, ...]

    def __call__(self, data: at.PyTree) -> at.PyTree:
        dataset_allowed = True
        if self.excluded_prefixes:
            dataset_id = str(data.pop("dataset_id"))
            dataset_allowed = not dataset_id.startswith(self.excluded_prefixes)
        value_target_valid = bool(data.pop("value_target_valid", True))
        data["value_loss_mask"] = np.asarray(dataset_allowed and value_target_valid, dtype=bool)
        return data


@dataclasses.dataclass(frozen=True)
class RequireFinite(DataTransformFn):
    """Raise when any of `keys` holds a non-finite value.

    A feature computed from the state's poses (the experts' relative gripper pose, projected gravity and UMI proprio)
    has no handling for a NaN, so a window whose poses are missing would only show up as a NaN loss. The data configs
    that keep such windows for video-only training are refused for models that read the state; this is the check at the
    point of use.
    """

    keys: tuple[str, ...]
    # Ends the refusal: why the values cannot be used and what to do about it.
    reason: str = "which the experts' pose features cannot take. Keep only windows with posed grippers."

    def __call__(self, data: at.PyTree) -> at.PyTree:
        for key in self.keys:
            values = np.asarray(data[key])
            if not np.all(np.isfinite(values)):
                dataset_id = data.get("dataset_id")
                raise ValueError(
                    f"{key!r} holds {int(np.sum(~np.isfinite(values)))} non-finite values"
                    + (f" in a sample of dataset {str(dataset_id)!r}" if dataset_id is not None else "")
                    + f", {self.reason}"
                )
        return data


@dataclasses.dataclass(frozen=True)
class CastRawVideoInputs(DataTransformFn):
    """Cast raw video arrays before they cross the compiled-step boundary."""

    dtype: Literal["float32", "bfloat16"]

    def __post_init__(self) -> None:
        if self.dtype not in ("float32", "bfloat16"):
            raise ValueError(f"Unsupported raw video input dtype: {self.dtype!r}.")

    def __call__(self, data: at.PyTree) -> at.PyTree:
        dtype = np.float32 if self.dtype == "float32" else ml_dtypes.bfloat16
        for key in (
            "observation_video",
            "observation_history_video",
            "prediction_video",
            "next_observation_video",
        ):
            if key in data:
                data[key] = np.asarray(data[key], dtype=dtype)
        return data


@dataclasses.dataclass(frozen=True)
class ValidateLatentTextInputs(DataTransformFn):
    """Reject a request whose per-latent prompt arrays do not follow the layout a served video model reads.

    A client that packs its own prompts (`text_embedding_lookup.pack_latent_prompt_embeddings`) sends
    `text_embeddings` `[text_seq_len, dim]`, `text_embeddings_mask` `[text_seq_len]`, `latent_text_masks`
    `[num_slots, text_seq_len]` and `latent_text_slots` `[num_latents]`. Slot 0 is the request's own prompt, which
    `text_embeddings_mask` selects and which the experts and the value readout read. The model's cross-attention
    reads whatever it is given, so a malformed array would condition on garbage instead of failing.

    `num_history_latents` counts the observation latents ahead of the prediction latents. Without
    `history_prompts` they all read slot 0; with it only the last one must, being the current frame's.
    With `history_reads_one_slot` (not alongside `history_prompts`) they instead all read one slot, which may be
    slot 0 or the slot of the step the current frame is in, as the recipes that leave a sample's own prompt in slot 0
    and give the history latents the step at frame 0 pack them. `prompts_per_sample` bounds the distinct prompts the
    prediction latents read, past which the model silently makes a latent read the previous latent's prompt.

    `text_key` names the array that holds the text: `text_embeddings` `[text_seq_len, dim]` for a client that
    encodes its own prompts, or `text_token_ids` `[text_seq_len]` for a request whose prompts a server encodes after
    this check.

    With `forbid_slot_zero_latents`, slot 0 is the text only the experts read and no latent may read it while the
    request's plan has windows: the plan the server's prompt transforms leave under `plan_key` (a mapping with
    `schedule_windows`, the number of windows the request's schedule had, or None without one) says so. Without a
    schedule every latent reads the request's prompt by design, slot 0 included.
    """

    num_slots: int
    num_latents: int
    num_history_latents: int
    history_prompts: bool
    prompts_per_sample: int | None = None
    history_reads_one_slot: bool = False
    text_key: Literal["text_embeddings", "text_token_ids"] = "text_embeddings"
    forbid_slot_zero_latents: bool = False
    plan_key: str | None = None

    def __post_init__(self) -> None:
        if self.history_reads_one_slot and self.history_prompts:
            raise ValueError(
                "history_reads_one_slot lets the history latents share one prompt, which history_prompts (a prompt "
                "of their own for each) contradicts."
            )
        if self.forbid_slot_zero_latents and self.plan_key is None:
            raise ValueError(
                "forbid_slot_zero_latents reads the request's plan, so it needs the plan_key it sits under."
            )

    def __call__(self, data: at.PyTree) -> at.PyTree:
        keys = (self.text_key, "text_embeddings_mask", "latent_text_masks", "latent_text_slots")
        missing = [key for key in keys if key not in data]
        if missing:
            raise ValueError(f"The request must carry per-latent prompts; missing {missing}.")
        text = np.asarray(data[self.text_key])
        text_mask = np.asarray(data["text_embeddings_mask"])
        slot_masks = np.asarray(data["latent_text_masks"])
        latent_slots = np.asarray(data["latent_text_slots"])
        expected_text_shape = "[text_seq_len, dim]" if self.text_key == "text_embeddings" else "[text_seq_len]"
        if text.ndim != (2 if self.text_key == "text_embeddings" else 1):
            raise ValueError(f"{self.text_key} must be {expected_text_shape}, got shape {text.shape}.")
        text_seq_len = text.shape[0]
        if text_mask.shape != (text_seq_len,) or text_mask.dtype != np.bool_:
            raise ValueError(
                f"text_embeddings_mask must be a bool array of shape ({text_seq_len},), "
                f"got {text_mask.dtype} {text_mask.shape}."
            )
        if slot_masks.shape != (self.num_slots, text_seq_len) or slot_masks.dtype != np.bool_:
            raise ValueError(
                f"latent_text_masks must be a bool array of shape ({self.num_slots}, {text_seq_len}), "
                f"got {slot_masks.dtype} {slot_masks.shape}."
            )
        if latent_slots.shape != (self.num_latents,) or not np.issubdtype(latent_slots.dtype, np.integer):
            raise ValueError(
                f"latent_text_slots must be an integer array of shape ({self.num_latents},), "
                f"got {latent_slots.dtype} {latent_slots.shape}."
            )
        if latent_slots.min() < 0 or latent_slots.max() >= self.num_slots:
            raise ValueError(f"latent_text_slots must lie in [0, {self.num_slots}), got {latent_slots.tolist()}.")
        if not np.array_equal(slot_masks[0], text_mask):
            raise ValueError(
                "latent_text_masks[0] must equal text_embeddings_mask: slot 0 is the request's own prompt."
            )
        read_slots = {0, *latent_slots.tolist()}
        empty_slots = sorted(read_slots - set(np.flatnonzero(slot_masks.any(axis=1)).tolist()))
        if empty_slots:
            raise ValueError(f"Slots {empty_slots} are read (slot 0 always is) but their masks select no text rows.")
        history_slots = latent_slots[: self.num_history_latents]
        if self.history_reads_one_slot:
            if len(set(history_slots.tolist())) != 1:
                raise ValueError(
                    "The history latents must all read one slot (history_reads_one_slot); "
                    f"got {history_slots.tolist()}."
                )
        else:
            pinned_history_slots = history_slots[-1:] if self.history_prompts else history_slots
            if pinned_history_slots.any():
                raise ValueError(
                    "The history latents must read slot 0, the current prompt "
                    f"(history_prompts={self.history_prompts}); got {history_slots.tolist()}."
                )
        num_distinct_prediction_slots = len(set(latent_slots[self.num_history_latents :].tolist()))
        if self.prompts_per_sample is not None and num_distinct_prediction_slots > self.prompts_per_sample:
            raise ValueError(
                f"The prediction latents read {num_distinct_prediction_slots} distinct prompts, more than the model "
                f"allows per sample ({self.prompts_per_sample})."
            )
        if self.forbid_slot_zero_latents:
            assert self.plan_key is not None
            if self.plan_key not in data:
                raise ValueError(f"The request carries no {self.plan_key!r}, so its schedule is unknown.")
            slot_zero_latents = np.flatnonzero(latent_slots == 0).tolist()
            if data[self.plan_key]["schedule_windows"] and slot_zero_latents:
                raise ValueError(
                    f"Latents {slot_zero_latents} read slot 0, the text only the experts read, under a prompt "
                    f"schedule (latent_text_slots {latent_slots.tolist()})."
                )
        return data


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # Per-dataset norm stats mapping: dataset_id -> {field -> NormStats}
    # When provided with dataset_id in data, routes each sample to its dataset's stats.
    per_dataset_norm_stats: dict[str, dict[str, NormStats]] | None = None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False
    # Per-key dim indices for which normalization should be a no-op. Implemented
    # by rewriting the underlying NormStats so the math becomes identity. Useful
    # for dims with degenerate q-range (causes quantile blowup) or dims already
    # in a model-friendly range (binary ±1 controls). Keys are flat-tree paths
    # (e.g. "actions", "state").
    skip_dims: Mapping[str, Sequence[int]] | None = None
    # Steps of the `action_history` field, normalized with rows of the per-step "actions" statistics; see
    # `_expand_norm_stats_for_action_history`. 0 when the data carries no action history.
    action_history_steps: int = 0
    # Scale floor of the quantile normalization. With a floor, a field is centered on the middle of its q01-to-q99 range
    # and divided by half that range, but by at least the floor, in float64 (`normalize.quantile_midpoint_scaling`); a
    # dimension the data barely moves is then not blown up, and a skipped dimension (q01=-1, q99=1) is the identity.
    # None uses `(x - q01) / (q99 - q01 + 1e-6) * 2 - 1`. Needs `use_quantiles`.
    quantile_scale_floor: float | None = None
    # Whether the expansion derived the `state_history` stats from `state` rather than receiving them. Strict mode
    # then does not require `state_history` in the data: samples without a state history are valid.
    _synthesized_state_history: bool = dataclasses.field(default=False, init=False, repr=False, compare=False)
    # The datasets of `per_dataset_norm_stats` whose raw statistics hold `state_history` themselves. Strict mode
    # requires a state history in the data for these; the other datasets' history statistics derive from their `state`.
    _datasets_with_explicit_state_history: frozenset[str] = dataclasses.field(
        default=frozenset(), init=False, repr=False, compare=False
    )

    def __post_init__(self):
        if self.quantile_scale_floor is not None and not self.use_quantiles:
            raise ValueError("quantile_scale_floor floors the quantile normalization, which needs use_quantiles=True.")
        # Expand norm_stats once at init to avoid recomputing on every call.
        if self.norm_stats is not None:
            stats = self.norm_stats
            if self.skip_dims:
                stats = _apply_skip_dims_to_stats(stats, self.skip_dims)
            flat_stats = flatten_dict(stats)
            object.__setattr__(
                self, "_synthesized_state_history", "state" in flat_stats and "state_history" not in flat_stats
            )
            stats = _expand_norm_stats_for_next_fields(stats)
            object.__setattr__(
                self, "norm_stats", _expand_norm_stats_for_action_history(stats, self.action_history_steps)
            )
            if self.use_quantiles:
                _assert_quantile_stats(self.norm_stats)
        if self.per_dataset_norm_stats is not None:
            expanded = {}
            datasets_with_explicit_state_history = set()
            for dataset_id, raw_stats in self.per_dataset_norm_stats.items():
                stats = _apply_skip_dims_to_stats(raw_stats, self.skip_dims) if self.skip_dims else raw_stats
                if "state_history" in flatten_dict(stats):
                    datasets_with_explicit_state_history.add(dataset_id)
                expanded[dataset_id] = _expand_norm_stats_for_action_history(
                    _expand_norm_stats_for_next_fields(stats), self.action_history_steps
                )
            object.__setattr__(self, "per_dataset_norm_stats", expanded)
            object.__setattr__(
                self, "_datasets_with_explicit_state_history", frozenset(datasets_with_explicit_state_history)
            )
            if self.use_quantiles:
                for stats in expanded.values():
                    _assert_quantile_stats(stats)

    def __call__(self, data: at.PyTree) -> at.PyTree:
        if self.norm_stats is None and self.per_dataset_norm_stats is None:
            return data

        if self.per_dataset_norm_stats is not None:
            if "dataset_id" not in data:
                raise ValueError(
                    "Normalize configured with per_dataset_norm_stats but 'dataset_id' field is missing from the "
                    f"batch. Available keys: {sorted(data.keys())}. The upstream pipeline must propagate "
                    "dataset_id (e.g. include it in the repack transform mapping)."
                )
            return self._normalize_per_dataset(data)

        _require_video_conditioning_action_stats(data, self.norm_stats)
        norm_stats = self.norm_stats
        if self.strict and self._synthesized_state_history and "state_history" not in data:
            norm_stats = _without_state_history_stats(norm_stats)
        return apply_tree(
            data,
            norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize_per_dataset(self, data: at.PyTree) -> at.PyTree:
        """Apply per-sample normalization based on dataset_id."""
        assert self.per_dataset_norm_stats is not None
        dataset_ids = np.asarray(data["dataset_id"])
        unique_ids = np.unique(dataset_ids)
        norm_fn = self._normalize_quantile if self.use_quantiles else self._normalize

        # Only copy arrays that will be modified
        keys_to_modify = {k for stats in self.per_dataset_norm_stats.values() for k in stats}
        result = dict(data)
        for key in keys_to_modify:
            if key in result and isinstance(result[key], np.ndarray):
                result[key] = result[key].copy()

        for dataset_id in unique_ids:
            dataset_id_str = dataset_id.decode("utf-8") if isinstance(dataset_id, bytes) else str(dataset_id)
            if dataset_id_str not in self.per_dataset_norm_stats:
                raise ValueError(
                    f"No normalization stats found for dataset '{dataset_id_str}'. "
                    f"Available datasets: {list(self.per_dataset_norm_stats.keys())}"
                )

            if (
                self.strict
                and dataset_id_str in self._datasets_with_explicit_state_history
                and "state_history" not in data
            ):
                raise ValueError(
                    f"Selector key state_history not found in tree: the statistics of dataset '{dataset_id_str}' "
                    "include state_history, which strict normalization requires in the data."
                )

            mask = dataset_ids == dataset_id
            _require_video_conditioning_action_stats(data, self.per_dataset_norm_stats[dataset_id_str])
            for key, field_stats in self.per_dataset_norm_stats[dataset_id_str].items():
                if key in result and isinstance(result[key], np.ndarray):
                    result[key][mask] = norm_fn(result[key][mask], field_stats)

        return result

    def _normalize(self, x, stats: NormStats):
        _assert_norm_stats_shape(x, stats)
        return (x - stats.mean) / (stats.std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        _assert_norm_stats_shape(x, stats)
        if self.quantile_scale_floor is not None:
            center, scale = quantile_midpoint_scaling(stats.q01, stats.q99, self.quantile_scale_floor)
            return ((x - center) / scale).astype(np.asarray(x).dtype)
        return (x - stats.q01) / (stats.q99 - stats.q01 + 1e-6) * 2.0 - 1.0


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # Per-dataset norm stats mapping: dataset_id -> {field -> NormStats}
    per_dataset_norm_stats: dict[str, dict[str, NormStats]] | None = None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # Per-key dim indices to skip (un)normalization for. Must match the
    # `Normalize` side; see `Normalize.skip_dims` for details.
    skip_dims: Mapping[str, Sequence[int]] | None = None
    # The inverse of `Normalize.quantile_scale_floor`; must match the `Normalize` side.
    quantile_scale_floor: float | None = None

    def __post_init__(self):
        if self.quantile_scale_floor is not None and not self.use_quantiles:
            raise ValueError("quantile_scale_floor floors the quantile normalization, which needs use_quantiles=True.")
        # Expand norm_stats once at init to avoid recomputing on every call.
        if self.norm_stats is not None:
            stats = self.norm_stats
            if self.skip_dims:
                stats = _apply_skip_dims_to_stats(stats, self.skip_dims)
            object.__setattr__(self, "norm_stats", _expand_norm_stats_for_next_fields(stats))
            if self.use_quantiles:
                _assert_quantile_stats(self.norm_stats)
        # Expand per-dataset norm stats
        if self.per_dataset_norm_stats is not None:
            expanded = {}
            for dataset_id, raw_stats in self.per_dataset_norm_stats.items():
                stats = _apply_skip_dims_to_stats(raw_stats, self.skip_dims) if self.skip_dims else raw_stats
                expanded[dataset_id] = _expand_norm_stats_for_next_fields(stats)
            object.__setattr__(self, "per_dataset_norm_stats", expanded)
            if self.use_quantiles:
                for stats in expanded.values():
                    _assert_quantile_stats(stats)

    def __call__(self, data: at.PyTree) -> at.PyTree:
        if self.norm_stats is None and self.per_dataset_norm_stats is None:
            return data

        if self.per_dataset_norm_stats is not None:
            if "dataset_id" not in data:
                raise ValueError(
                    "Unnormalize configured with per_dataset_norm_stats but 'dataset_id' field is missing from the "
                    f"batch. Available keys: {sorted(data.keys())}. The upstream pipeline must propagate "
                    "dataset_id (e.g. include it in the repack transform mapping)."
                )
            return self._unnormalize_per_dataset(data)

        _require_video_conditioning_action_stats(data, self.norm_stats)
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=False,
        )

    def _unnormalize_per_dataset(self, data: at.PyTree) -> at.PyTree:
        """Apply per-sample unnormalization based on dataset_id."""
        assert self.per_dataset_norm_stats is not None
        dataset_ids = np.asarray(data["dataset_id"])
        unique_ids = np.unique(dataset_ids)
        unnorm_fn = self._unnormalize_quantile if self.use_quantiles else self._unnormalize

        # Only copy arrays that will be modified
        keys_to_modify = {k for stats in self.per_dataset_norm_stats.values() for k in stats}
        result = dict(data)
        for key in keys_to_modify:
            if key in result and isinstance(result[key], np.ndarray):
                result[key] = result[key].copy()

        for dataset_id in unique_ids:
            dataset_id_str = dataset_id.decode("utf-8") if isinstance(dataset_id, bytes) else str(dataset_id)
            if dataset_id_str not in self.per_dataset_norm_stats:
                raise ValueError(
                    f"No normalization stats found for dataset '{dataset_id_str}'. "
                    f"Available datasets: {list(self.per_dataset_norm_stats.keys())}"
                )

            mask = dataset_ids == dataset_id
            _require_video_conditioning_action_stats(data, self.per_dataset_norm_stats[dataset_id_str])
            for key, field_stats in self.per_dataset_norm_stats[dataset_id_str].items():
                if key in result and isinstance(result[key], np.ndarray):
                    result[key][mask] = unnorm_fn(result[key][mask], field_stats)

        return result

    def _unnormalize(self, x, stats: NormStats):
        _assert_norm_stats_shape(x, stats)
        return x * (stats.std + 1e-6) + stats.mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        _assert_norm_stats_shape(x, stats)
        if self.quantile_scale_floor is not None:
            center, scale = quantile_midpoint_scaling(stats.q01, stats.q99, self.quantile_scale_floor)
            return (x * scale + center).astype(np.asarray(x).dtype)
        return (x + 1.0) / 2.0 * (stats.q99 - stats.q01 + 1e-6) + stats.q01


def _expand_clip_bounds_for_next_fields(
    clip_bounds: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Clip-bounds analogue of `_expand_norm_stats_for_next_fields`.

    The next_ action & state fields are clipped with the same bounds as their
    base field, so transition data is clipped identically to the single-step `actions`/`state`.
    """
    expanded = dict(clip_bounds)
    if "state" in expanded:
        expanded.setdefault("next_state", expanded["state"])
        expanded.setdefault("state_history", expanded["state"])
    if "actions" in expanded:
        expanded.setdefault("next_actions", expanded["actions"])
        expanded.setdefault("video_conditioning_actions", expanded["actions"])
        expanded.setdefault("action_history", expanded["actions"])
    return expanded


@dataclasses.dataclass(frozen=True)
class Clip(DataTransformFn):
    """Clip values to a specified range for selected keys."""

    # Keys to clip with their bounds: {key: (min, max)}
    clip_bounds: dict[str, tuple[float, float]]

    def __post_init__(self):
        # Expand so next_ fields inherit their base field's bound, mirroring
        # Normalize's stat expansion.
        object.__setattr__(self, "clip_bounds", _expand_clip_bounds_for_next_fields(self.clip_bounds))

    def __call__(self, data: at.PyTree) -> at.PyTree:
        if not self.clip_bounds:
            return data
        return apply_tree(data, self.clip_bounds, self._clip)

    def _clip(self, x, bounds: tuple[float, float]):
        return np.clip(x, bounds[0], bounds[1])


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    """Resizes every camera image.

    `mode="pad"` preserves the aspect ratio by padding with black; `mode="stretch"` squashes each axis
    independently, which is what checkpoints trained on directly resized frames expect.
    """

    height: int
    width: int
    mode: Literal["pad", "stretch"] = "pad"

    def __post_init__(self) -> None:
        if self.mode not in ("pad", "stretch"):
            raise ValueError(f"Unknown resize mode {self.mode!r}; expected 'pad' or 'stretch'.")

    def _resize(self, image):
        resize_fn = image_tools.resize_stretch if self.mode == "stretch" else image_tools.resize_with_pad
        return resize_fn(image, self.height, self.width)

    def __call__(self, data: at.PyTree) -> at.PyTree:
        data["image"] = {k: self._resize(v) for k, v in data["image"].items()}
        # next_image is present in RL/transition pipelines.
        if "next_image" in data:
            data["next_image"] = {k: self._resize(v) for k, v in data["next_image"].items()}
        return data


@dataclasses.dataclass(frozen=True)
class SliceActions(DataTransformFn):
    """Keeps the leading `num_dims` action dimensions, dropping the model's padding dimensions.

    Meant for model output transforms: it must run before `Unnormalize`, whose statistics only cover the
    native dimensions.
    """

    num_dims: int

    def __call__(self, data: at.PyTree) -> at.PyTree:
        actions = data["actions"]
        if actions.shape[-1] < self.num_dims:
            raise ValueError(f"Cannot keep {self.num_dims} action dims of an action array shaped {actions.shape}.")
        data["actions"] = actions[..., : self.num_dims]
        return data


def _split_chunk_delta_groups(
    action_space: "_state_action_spaces.StateActionSpaceSpec",
    state_space: "_state_action_spaces.StateActionSpaceSpec",
) -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int, "_state_action_spaces.DimensionSpec"]],
    list[tuple[int, int]],
]:
    """Match chunk-delta action groups to same-named state groups.

    Returns linear `(action_start, action_end, state_start, state_end)` spans; when
    `action_space.chunk_delta_frame == "wrist"`, `(action_start, state_start, state_orientation)` triples for
    each `<prefix>_position` group (e.g. `left_eef_position`), which rotate into the frame of the state's
    `<prefix>_orientation` group; then `(action_start, state_start)` pairs for rotation-6D groups.
    """
    state_dimensions = {dimension.name: dimension for dimension in state_space.dimensions}
    linear_groups: list[tuple[int, int, int, int]] = []
    wrist_position_groups: list[tuple[int, int, _state_action_spaces.DimensionSpec]] = []
    rotation_6d_groups: list[tuple[int, int]] = []
    for action_dimension in action_space.dimensions:
        if not action_dimension.chunk_delta:
            continue
        if action_dimension.name not in state_dimensions:
            raise ValueError(f"Chunk-delta action group '{action_dimension.name}' is absent from the state space")
        state_dimension = state_dimensions[action_dimension.name]
        if action_dimension.interpolation_type == "rotation_6d":
            if state_dimension.interpolation_type != "slerp":
                raise ValueError(
                    f"rotation_6d action group '{action_dimension.name}' requires a quaternion state group"
                )
            rotation_6d_groups.append((action_dimension.start_idx, state_dimension.start_idx))
        else:
            if action_dimension.dim != state_dimension.dim:
                raise ValueError(
                    f"Chunk-delta group '{action_dimension.name}' has action width {action_dimension.dim} "
                    f"but state width {state_dimension.dim}"
                )
            if action_space.chunk_delta_frame == "wrist" and action_dimension.name.endswith("_position"):
                orientation_name = action_dimension.name.removesuffix("_position") + "_orientation"
                state_orientation = state_dimensions.get(orientation_name)
                if state_orientation is None or state_orientation.interpolation_type != "slerp":
                    raise ValueError(
                        f"Wrist-frame chunk deltas rotate '{action_dimension.name}' into the frame of a quaternion "
                        f"state group '{orientation_name}', which the state space lacks"
                    )
                if action_dimension.dim != 3:
                    raise ValueError(
                        f"Wrist-frame position group '{action_dimension.name}' must be 3-wide, "
                        f"got {action_dimension.dim}"
                    )
                wrist_position_groups.append((action_dimension.start_idx, state_dimension.start_idx, state_orientation))
            else:
                linear_groups.append(
                    (
                        action_dimension.start_idx,
                        action_dimension.end_idx,
                        state_dimension.start_idx,
                        state_dimension.end_idx,
                    )
                )
    return linear_groups, wrist_position_groups, rotation_6d_groups


def _compose_with_state(
    r_action: "Rotation",
    r_state: "Rotation",
    *,
    delta_frame: Literal["base", "wrist"],
    to_delta: bool,
) -> "Rotation":
    """Compose an action rotation with its chunk's state rotation.

    Base-frame deltas are R_action @ R_state^-1 and invert as R_delta @ R_state; wrist-frame deltas are
    R_state^-1 @ R_action and invert as R_state @ R_delta.
    """
    if delta_frame == "base":
        return r_action * (r_state.inv() if to_delta else r_state)
    return (r_state.inv() if to_delta else r_state) * r_action


def _apply_rotation_6d(
    state: at.Float[np.ndarray, "*b state_dim"],
    actions: at.Float[np.ndarray, "*b horizon action_dim"],
    action_start: int,
    state_start: int,
    *,
    delta_frame: Literal["base", "wrist"],
    to_delta: bool,
) -> None:
    """Compose a Zhou-6D action rotation with an xyzw quaternion state in place.

    The composition follows `_compose_with_state`, and the result is encoded back into the action's
    Zhou-6D representation. Where the state's or the action's rotation is NaN (a pose that was not
    recorded), the result is NaN.
    """
    from scipy.spatial.transform import Rotation

    from optimist_core import unified_state_action_spaces as _spaces

    action_rot6d = actions[..., action_start : action_start + 6]
    state_quat = state[..., state_start : state_start + 4]
    leading = action_rot6d.shape[:-1]
    flat_batch_size = int(np.prod(leading))
    flat_state_quat = np.broadcast_to(state_quat[..., None, :], (*leading, 4)).reshape(flat_batch_size, 4)
    flat_action_rot6d = action_rot6d.reshape(flat_batch_size, 6)
    recorded = np.isfinite(flat_state_quat).all(axis=1) & np.isfinite(flat_action_rot6d).all(axis=1)
    composed = np.full((flat_batch_size, 6), np.nan, dtype=actions.dtype)
    if recorded.any():
        r_state = Rotation.from_quat(flat_state_quat[recorded])
        r_action = Rotation.from_quat(_spaces.rot6d_to_quat_xyzw_np(flat_action_rot6d[recorded]))
        r_out = _compose_with_state(r_action, r_state, delta_frame=delta_frame, to_delta=to_delta)
        composed[recorded] = _spaces.quat_xyzw_to_rot6d_np(r_out.as_quat())
    actions[..., action_start : action_start + 6] = composed.reshape(*leading, 6)


def _apply_wrist_position(
    state: at.Float[np.ndarray, "*b state_dim"],
    actions: at.Float[np.ndarray, "*b horizon action_dim"],
    action_start: int,
    state_start: int,
    state_orientation: "_state_action_spaces.DimensionSpec",
    *,
    to_delta: bool,
) -> None:
    """Move a 3-wide position slice of `actions` into or out of the state's wrist frame, in place.

    `to_delta=True` writes R_state^T (p_action - p_state); `False` writes p_state + R_state @ p_delta.
    State is broadcast over the chunk axis. Where the state's orientation is NaN (a pose that was not
    recorded), the result is NaN.
    """
    from scipy.spatial.transform import Rotation

    positions = actions[..., action_start : action_start + 3]
    leading = positions.shape[:-1]
    flat_batch_size = int(np.prod(leading))
    state_position = np.broadcast_to(
        np.asarray(state[..., state_start : state_start + 3])[..., None, :], positions.shape
    )
    orientation = np.asarray(state[..., state_orientation.start_idx : state_orientation.end_idx])
    orientation_broadcast = np.broadcast_to(orientation[..., None, :], (*leading, state_orientation.dim))
    flat_orientation = orientation_broadcast.reshape(flat_batch_size, state_orientation.dim)
    flat_positions = positions.reshape(flat_batch_size, 3)
    flat_state_position = state_position.reshape(flat_batch_size, 3)
    recorded = np.isfinite(flat_orientation).all(axis=1)
    moved = np.full((flat_batch_size, 3), np.nan, dtype=actions.dtype)
    if recorded.any():
        r_state = Rotation.from_quat(flat_orientation[recorded])
        if to_delta:
            moved[recorded] = r_state.inv().apply(flat_positions[recorded] - flat_state_position[recorded])
        else:
            moved[recorded] = r_state.apply(flat_positions[recorded]) + flat_state_position[recorded]
    actions[..., action_start : action_start + 3] = moved.reshape(*leading, 3)


def chunk_wise_delta_actions(
    actions: at.Float[np.ndarray, "*b horizon action_dim"],
    state: at.Float[np.ndarray, "*b state_dim"],
    action_space: "_state_action_spaces.StateActionSpaceSpec",
    state_space: "_state_action_spaces.StateActionSpaceSpec | None" = None,
) -> at.Float[np.ndarray, "*b horizon action_dim"]:
    """Convert absolute action chunks to chunk-wise delta relative to `state`.

    State is broadcast over the action horizon. For each dimension marked
    `chunk_delta=True` in `action_space`:
    - linear / step dims: subtract state from the action chunk;
    - under `chunk_delta_frame="wrist"`, `<prefix>_position` dims instead write R_state^T (p_action - p_state),
      with R_state the state's `<prefix>_orientation`;
    - 6D rotation dims: decode to SO(3), compose as R_action @ R_state^-1 (wrist frame: R_state^-1 @ R_action),
      and re-encode.

    Other dims pass through unchanged. A value that was not recorded is NaN (a dataset without a robot, or a
    gripper whose pose was not tracked in a window), and every delta taken against it is NaN: datasets that
    keep such windows train models that read no actions. An all-zero quaternion is not such a value and raises.
    """
    linear_groups, wrist_position_groups, rotation_6d_groups = _split_chunk_delta_groups(
        action_space, action_space if state_space is None else state_space
    )
    delta_frame = action_space.chunk_delta_frame
    actions_delta = np.array(actions)
    for action_start, action_end, state_start, state_end in linear_groups:
        actions_delta[..., action_start:action_end] = (
            actions[..., action_start:action_end] - state[..., None, state_start:state_end]
        )
    for action_start, state_start, state_orientation in wrist_position_groups:
        _apply_wrist_position(state, actions_delta, action_start, state_start, state_orientation, to_delta=True)
    for action_start, state_start in rotation_6d_groups:
        _apply_rotation_6d(state, actions_delta, action_start, state_start, delta_frame=delta_frame, to_delta=True)
    return actions_delta


def inverse_chunk_wise_delta_actions(
    actions: at.Float[np.ndarray, "*b horizon action_dim"],
    state: at.Float[np.ndarray, "*b state_dim"],
    action_space: "_state_action_spaces.StateActionSpaceSpec",
    state_space: "_state_action_spaces.StateActionSpaceSpec | None" = None,
) -> at.Float[np.ndarray, "*b horizon action_dim"]:
    """Inverse of `chunk_wise_delta_actions`: add `state` back to delta actions.

    Same shape contract as `chunk_wise_delta_actions`. Subtraction becomes addition, wrist-frame
    positions rotate back out of the state's wrist frame, and rotations compose with R_state instead
    of R_state^-1.
    """
    linear_groups, wrist_position_groups, rotation_6d_groups = _split_chunk_delta_groups(
        action_space, action_space if state_space is None else state_space
    )
    delta_frame = action_space.chunk_delta_frame
    actions_abs = np.array(actions)
    for action_start, action_end, state_start, state_end in linear_groups:
        actions_abs[..., action_start:action_end] = (
            actions[..., action_start:action_end] + state[..., None, state_start:state_end]
        )
    for action_start, state_start, state_orientation in wrist_position_groups:
        _apply_wrist_position(state, actions_abs, action_start, state_start, state_orientation, to_delta=False)
    for action_start, state_start in rotation_6d_groups:
        _apply_rotation_6d(state, actions_abs, action_start, state_start, delta_frame=delta_frame, to_delta=False)
    return actions_abs


@dataclasses.dataclass(frozen=True)
class ChunkWiseDeltaActions(DataTransformFn):
    """Convert absolute action chunks to chunk-wise delta representation.

    For each action chunk dimension marked `chunk_delta=True`:
    - For linear / step dims, subtract current state:
          actions_delta[i, :] = actions[i, :] - state[:]
    - For 6D rotations, compose the relative rotation R_action @ R_state^-1 on SO(3)
      (component-wise subtraction is not a valid rotation delta) and encode its first
      two rotation-matrix columns.

    With `action_space.chunk_delta_frame="wrist"`, positions and rotations are instead
    expressed in the wrist frame of the reference state (see `chunk_wise_delta_actions`).

    For next_actions, uses next_state as the reference.

    Important: This transform should be applied BEFORE normalization so that
    normalization statistics are computed in the chunk-wise-delta space.

    Args:
        action_space: StateActionSpaceSpec defining which dimensions have chunk_delta=True.
            Delta is applied only to dimensions where chunk_delta=True in the spec.
        state_space: State schema whose same-named groups supply each chunk's reference values (and, for
            wrist-frame deltas, the `<prefix>_orientation` rotation). Defaults to `action_space`.
        reference_key: Key of the reference the current chunks are relative to. Any key but "state" names a separate
            reference (`ExtractedTransition.chunk_delta_reference`, laid out by `state_space`), which is popped so it
            goes no further; it has no successor, so `next_actions` are then rejected.
    """

    action_space: "_state_action_spaces.StateActionSpaceSpec"
    state_space: "_state_action_spaces.StateActionSpaceSpec | None" = None
    reference_key: str = "state"

    def __call__(self, data: at.PyTree) -> at.PyTree:
        state_space = self.action_space if self.state_space is None else self.state_space
        if not any(_split_chunk_delta_groups(self.action_space, state_space)):
            raise ValueError(
                "ChunkWiseDeltaActions requires at least one dimension with chunk_delta=True "
                f"in the action space, but got: {self.action_space}"
            )
        if self.reference_key == "state":
            reference = data["state"]
        else:
            if "next_actions" in data:
                raise ValueError(f"The chunk-delta reference {self.reference_key!r} has no successor for next_actions.")
            reference = data.pop(self.reference_key)

        # Actions are absent at inference time, where the model generates them.
        if "actions" in data:
            data["actions"] = chunk_wise_delta_actions(data["actions"], reference, self.action_space, state_space)
        if "video_conditioning_actions" in data:
            data["video_conditioning_actions"] = chunk_wise_delta_actions(
                data["video_conditioning_actions"], reference, self.action_space, state_space
            )
        # Past steps are expressed relative to the current state exactly like the chunk ahead.
        if "action_history" in data:
            data["action_history"] = chunk_wise_delta_actions(
                data["action_history"], reference, self.action_space, state_space
            )
        # next_actions / next_state are only produced in rl_mode; skip when absent.
        if "next_actions" in data and "next_state" in data:
            data["next_actions"] = chunk_wise_delta_actions(
                data["next_actions"], data["next_state"], self.action_space, state_space
            )
        return data


@dataclasses.dataclass(frozen=True)
class ZeroAbsentArms(DataTransformFn):
    """Zero the normalized state and action values of the arms a sample's dataset records nothing for.

    Runs after `Normalize`. `arm_present` (one flag per arm of `ARMS`, see `configure_arm_presence`) selects the
    arms; their placeholder values (`fill_absent_arms_np`) become zeros in the state, next state, action chunks,
    video-conditioning actions and action history, so the model reads no meaningless
    input for them. The action loss skips their dimensions through `action_mask`.
    """

    action_space: "_state_action_spaces.StateActionSpaceSpec"
    state_space: "_state_action_spaces.StateActionSpaceSpec | None" = None

    def __call__(self, data: at.PyTree) -> at.PyTree:
        # Imported here, as this module imports the unified spaces only for type checking (it pulls in scipy).
        from optimist_core.unified_state_action_spaces import ARMS

        if "arm_present" not in data:
            raise ValueError("ZeroAbsentArms needs each sample's arm_present from the data pipeline.")
        state_space = self.action_space if self.state_space is None else self.state_space
        arm_present = np.asarray(data["arm_present"], dtype=bool)
        if arm_present.shape[-1] != len(ARMS):
            raise ValueError(f"arm_present has {arm_present.shape[-1]} flags, but there are {len(ARMS)} arms.")
        # Each key's space and the number of axes between the sample's leading axes and its dimension axis.
        keys_with_space_and_inner_axes = (
            ("state", state_space, 0),
            ("next_state", state_space, 0),
            ("actions", self.action_space, 1),
            ("next_actions", self.action_space, 1),
            ("video_conditioning_actions", self.action_space, 1),
            ("action_history", self.action_space, 1),
        )
        for arm_index, arm in enumerate(ARMS):
            absent = ~arm_present[..., arm_index]
            if not absent.any():
                continue
            for key, spec, num_inner_axes in keys_with_space_and_inner_axes:
                if key not in data:
                    continue
                values = np.asarray(data[key])
                arm_dims = spec.arm_dimension_mask(arm)
                if values.shape[-1] < arm_dims.size:
                    raise ValueError(f"{key} has {values.shape[-1]} dims, but the space has {arm_dims.size}.")
                padded_arm_dims = np.pad(arm_dims, (0, values.shape[-1] - arm_dims.size))
                absent_rows = absent.reshape(absent.shape + (1,) * (num_inner_axes + 1))
                data[key] = np.where(absent_rows & padded_arm_dims, np.zeros((), dtype=values.dtype), values)
        return data


@dataclasses.dataclass(frozen=True)
class InverseChunkWiseDeltaActions(DataTransformFn):
    """Convert chunk-wise delta actions back to absolute actions.

    Used at inference time to convert model-predicted chunk-wise delta actions
    (trained with ChunkWiseDeltaActions) back into absolute actions that the
    environment can consume. Linear groups add the matching state group. Rotation-6D
    groups compose the predicted delta rotation with the state rotation on SO(3).
    Non-delta dimensions pass through unchanged.

    Requires that the reference (`state`, or the separate one `reference_key` names) is in the same unnormalized
    coordinate frame as was used at training time when ChunkWiseDeltaActions was applied.

    `reference_key` names a reference other than the state, laid out by `state_space`: the current joints of a model
    whose actions live in another space than its state (YAM's commanded joints beside its gripper-pose state). It is
    popped, so it goes no further than this transform.
    """

    action_space: "_state_action_spaces.StateActionSpaceSpec"
    state_space: "_state_action_spaces.StateActionSpaceSpec | None" = None
    reference_key: str = "state"

    def __call__(self, data: at.PyTree) -> at.PyTree:
        state_space = self.action_space if self.state_space is None else self.state_space
        if not any(_split_chunk_delta_groups(self.action_space, state_space)):
            raise ValueError(
                "InverseChunkWiseDeltaActions requires at least one dimension with chunk_delta=True "
                f"in the action space, but got: {self.action_space}"
            )

        reference = data["state"] if self.reference_key == "state" else data.pop(self.reference_key)
        data["actions"] = inverse_chunk_wise_delta_actions(data["actions"], reference, self.action_space, state_space)
        return data


def flatten_dict(tree: at.PyTree) -> dict:
    """Flatten a nested dictionary. Uses '/' as the separator."""
    return traverse_util.flatten_dict(tree, sep="/")


def unflatten_dict(tree: dict) -> at.PyTree:
    """Unflatten a flattened dictionary. Assumes that '/' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep="/")


def apply_tree[T, S](
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)


# Fields holding a base field's quantity at the next step, mapped to that base field.
# Such a field is normalized with its base field's statistics when the statistics have no entry of its own.
_NEXT_FIELD_SOURCE_KEYS = {
    "next_state": "state",
    "next_actions": "actions",
}
# Fields that take their base field's `skip_dims` entry when `skip_dims` has none of their own.
_SKIP_DIMS_SOURCE_KEYS = {**_NEXT_FIELD_SOURCE_KEYS, "video_conditioning_actions": "actions"}
# Fields normalized with their base field's statistics when the statistics have no entry of their own. The past
# states of `state_history` take the state's statistics but not its `skip_dims`.
_NORM_STATS_SOURCE_KEYS = {**_NEXT_FIELD_SOURCE_KEYS, "state_history": "state"}


def _apply_skip_dims_to_stats(
    norm_stats: at.PyTree[NormStats], skip_dims: Mapping[str, Sequence[int]]
) -> at.PyTree[NormStats]:
    """Rewrite NormStats so listed dims become identity under both z-score and quantile.

    Setting `mean=0, std=1, q01=-1, q99=1` on a dim makes the bulk transforms
    a no-op for that dim:
    - z-score: `(x - 0) / (1 + eps) ≈ x`
    - quantile: `(x - (-1)) / (1 - (-1)) * 2 - 1 == x`

    Used to opt specific dims out of normalization without forking the
    transform code. `skip_dims` keys correspond to flat-tree keys (e.g.
    "actions", "state"). A field in `_SKIP_DIMS_SOURCE_KEYS` without an entry of its own takes its base
    field's, so the same dims stay unnormalized in, for example, a state and its next state even when the
    statistics carry a separate "next_state" entry (as `remap_chunk_delta_norm_stats` produces); that entry's
    other dims keep its own statistics.
    """
    flat = flatten_dict(norm_stats)
    for key, stats in list(flat.items()):
        indices_for_key = skip_dims.get(key)
        if indices_for_key is None and key in _SKIP_DIMS_SOURCE_KEYS:
            indices_for_key = skip_dims.get(_SKIP_DIMS_SOURCE_KEYS[key])
        if indices_for_key is None:
            continue
        indices = np.asarray(indices_for_key, dtype=np.int64)
        if indices.size == 0:
            continue
        mean = np.array(stats.mean, copy=True)
        std = np.array(stats.std, copy=True)
        valid = indices[indices < mean.shape[-1]]
        mean[..., valid] = 0.0
        std[..., valid] = 1.0
        q01 = None
        q99 = None
        if stats.q01 is not None:
            q01 = np.array(stats.q01, copy=True)
            q01[..., valid] = -1.0
        if stats.q99 is not None:
            q99 = np.array(stats.q99, copy=True)
            q99[..., valid] = 1.0
        flat[key] = NormStats(mean=mean, std=std, q01=q01, q99=q99)
    return unflatten_dict(flat)


def _expand_norm_stats_for_next_fields(norm_stats: at.PyTree[NormStats]) -> at.PyTree[NormStats]:
    """Give each `_NORM_STATS_SOURCE_KEYS` field without statistics of its own its base field's statistics."""
    flat_stats = flatten_dict(norm_stats)
    for key, source_key in _NORM_STATS_SOURCE_KEYS.items():
        if source_key in flat_stats and key not in flat_stats:
            flat_stats[key] = flat_stats[source_key]
    return unflatten_dict(flat_stats)


def _without_state_history_stats(norm_stats: at.PyTree[NormStats]) -> at.PyTree[NormStats]:
    flat_stats = flatten_dict(norm_stats)
    del flat_stats["state_history"]
    return unflatten_dict(flat_stats)


def _expand_norm_stats_for_action_history(
    norm_stats: at.PyTree[NormStats], action_history_steps: int
) -> at.PyTree[NormStats]:
    """Add `action_history` stats built from rows of the per-step `actions` stats.

    The history row for the pose reached `m` steps before the current one spans `m` steps relative to the current
    pose, as does action step `m - 1` (the pose reached `m` steps ahead), so it reuses that step's statistics: row
    `i` of the oldest-first history takes action step `action_history_steps - 1 - i`.
    """
    if not action_history_steps:
        return norm_stats
    flat_stats = flatten_dict(norm_stats)
    if "actions" not in flat_stats:
        raise ValueError("action_history normalization needs per-step 'actions' statistics.")
    action_stats = flat_stats["actions"]
    if np.ndim(action_stats.mean) != 2 or np.shape(action_stats.mean)[0] < action_history_steps:
        raise ValueError(
            f"action_history_steps={action_history_steps} needs per-step 'actions' statistics with at least that "
            f"many steps, got shape {np.shape(action_stats.mean)}."
        )
    steps = np.arange(action_history_steps - 1, -1, -1)

    def rows(values: np.ndarray | None) -> np.ndarray | None:
        return None if values is None else np.asarray(values)[steps]

    flat_stats["action_history"] = NormStats(
        mean=rows(action_stats.mean), std=rows(action_stats.std), q01=rows(action_stats.q01), q99=rows(action_stats.q99)
    )
    return unflatten_dict(flat_stats)


def _require_video_conditioning_action_stats(data: at.PyTree, norm_stats: at.PyTree[NormStats]) -> None:
    if "video_conditioning_actions" in data and "video_conditioning_actions" not in flatten_dict(norm_stats):
        raise ValueError(
            "video_conditioning_actions requires dedicated normalization statistics for its full horizon; "
            "recompute norm stats for this config."
        )


def _assert_norm_stats_shape(x: np.ndarray, stats: NormStats) -> None:
    for name, values in (("mean", stats.mean), ("std", stats.std), ("q01", stats.q01), ("q99", stats.q99)):
        if values is None:
            continue
        if values.ndim == 0:
            continue
        if values.ndim > x.ndim or tuple(values.shape) != tuple(x.shape[-values.ndim :]):
            raise ValueError(
                f"Normalization {name} shape {values.shape} is incompatible with value shape {x.shape}; "
                "normalization statistics are never repeated across sequence positions."
            )


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
