"""VAE encode descriptors: which frames each observation or prediction latent is encoded from.

The video VAE is causal: a fresh-cache encode (one started with an empty causal cache) of
`1 + k * ds` frames yields `1 + k` latents (`ds` is the temporal downsample factor).
Latent slot 0 covers the first input frame alone and each later slot covers `ds` frames,
with every earlier input frame as causal context. A `VaeEncodeDescriptor` spells out one
such encode and which of its slots are emitted. Descriptors are addressed in seconds
relative to the current step; the frame at offset 0.0 is the anchor frame, the last frame
of `observation_video`. `LatentDescriptorLayout` resolves descriptors to positions in the
loaded observation and prediction videos.
"""

from __future__ import annotations

import dataclasses
import itertools

# Float slack for comparing second-offsets: distinguishing history (<= 0) from future,
# and snapping future offsets onto the prediction grid. 0.0 is the anchor frame and
# counts as history.
OFFSET_EPSILON = 1e-6


def is_history_offset(offset_seconds: float) -> bool:
    """Whether a second-offset lies at or before the anchor frame."""
    return offset_seconds <= OFFSET_EPSILON


def is_anchor_offset(offset_seconds: float) -> bool:
    return abs(offset_seconds) <= OFFSET_EPSILON


@dataclasses.dataclass(frozen=True)
class VaeEncodeDescriptor:
    """One fresh-cache VAE encode over an explicit frame sequence, addressed in seconds.

    `chunks` is the full input partition in slot order; `emitted_slots` selects which slots'
    latents are emitted, in that order. Unemitted chunks still shape the emitted latents
    through the causal cache, which is their purpose.

    Offsets are seconds relative to the current step: 0.0 is the anchor frame, negative is
    history, positive is prediction. They must increase strictly across the flattened
    partition but need not be evenly spaced; a sparse chunk feeds the VAE a time-compressed
    clip. Encodes are fresh-cache and strictly causal, so a latent's identity is (the exact
    input sequence, its slot): the same covered frames behind different context frames
    produce different latents.
    """

    chunks: tuple[tuple[float, ...], ...]
    emitted_slots: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.chunks:
            raise ValueError("VaeEncodeDescriptor.chunks must be non-empty.")
        if any(not chunk for chunk in self.chunks):
            raise ValueError(f"VaeEncodeDescriptor.chunks must all be non-empty; got {self.chunks}.")
        if len(self.chunks[0]) != 1:
            raise ValueError(
                "VaeEncodeDescriptor.chunks[0] must contain exactly one offset (the causal VAE always encodes "
                f"the first input frame into its own latent); got {self.chunks[0]}."
            )
        offsets = self.input_offsets
        if any(later <= earlier for earlier, later in itertools.pairwise(offsets)):
            raise ValueError(
                f"VaeEncodeDescriptor offsets must be strictly increasing across the flattened partition; "
                f"got {offsets}."
            )
        if not self.emitted_slots:
            raise ValueError("VaeEncodeDescriptor.emitted_slots must be non-empty.")
        if len(set(self.emitted_slots)) != len(self.emitted_slots):
            raise ValueError(f"VaeEncodeDescriptor.emitted_slots must not repeat; got {self.emitted_slots}.")
        if any(slot < 0 or slot >= len(self.chunks) for slot in self.emitted_slots):
            raise ValueError(
                f"VaeEncodeDescriptor.emitted_slots must be in [0, {len(self.chunks) - 1}]; got {self.emitted_slots}."
            )

    @property
    def input_offsets(self) -> tuple[float, ...]:
        """All input second-offsets of the encode, flattened in slot order."""
        return tuple(offset for chunk in self.chunks for offset in chunk)

    @property
    def emitted_chunks(self) -> tuple[tuple[float, ...], ...]:
        """Covered second-offsets of each emitted latent, in emission order."""
        return tuple(self.chunks[slot] for slot in self.emitted_slots)


# Encode the anchor frame alone and condition on its single latent.
DEFAULT_OBS_LATENT_DESCRIPTORS = (VaeEncodeDescriptor(chunks=((0.0,),), emitted_slots=(0,)),)


def _is_whole_number_of_chunks(prediction_video_offsets: tuple[float, ...], ds: int) -> bool:
    return bool(prediction_video_offsets) and len(prediction_video_offsets) % ds == 0


def uniform_chunk_positions(num_frames: int, ds: int) -> tuple[tuple[int, ...], ...]:
    """Frame positions per latent when the VAE encodes consecutive `ds`-frame chunks; the last chunk may be short."""
    return tuple(tuple(range(start, min(start + ds, num_frames))) for start in range(0, num_frames, ds))


def _grid_tiles(prediction_video_offsets: tuple[float, ...], ds: int) -> tuple[tuple[float, ...], ...]:
    """The prediction grid split into consecutive `ds`-sized chunks (callers guarantee whole chunks)."""
    return tuple(
        tuple(prediction_video_offsets[position] for position in chunk)
        for chunk in uniform_chunk_positions(len(prediction_video_offsets), ds)
    )


def pred_descriptors_continue_obs_encode(
    obs_descriptors: tuple[VaeEncodeDescriptor, ...],
    pred_descriptors: tuple[VaeEncodeDescriptor, ...],
    prediction_video_offsets: tuple[float, ...],
    vae_temporal_downsample_factor: int,
) -> bool:
    """Whether the prediction encode is the observation encode continued onto the prediction grid.

    True when a single obs descriptor emits every slot and a single pred descriptor's chunks are
    those obs chunks followed by the grid tiled into `ds`-sized chunks, emitting exactly the
    tiles. Both descriptors then describe one fresh-cache encode, so the pred latents were
    produced behind exactly the context the obs latents carry and the decoder can be seeded
    with the obs latents instead of the anchor frame's alone.
    """
    ds = vae_temporal_downsample_factor
    if len(obs_descriptors) != 1 or len(pred_descriptors) != 1:
        return False
    (obs_descriptor,) = obs_descriptors
    (pred_descriptor,) = pred_descriptors
    if obs_descriptor.emitted_slots != tuple(range(len(obs_descriptor.chunks))):
        return False
    if not _is_whole_number_of_chunks(prediction_video_offsets, ds):
        return False
    grid_tiles = _grid_tiles(prediction_video_offsets, ds)
    num_context_chunks = len(obs_descriptor.chunks)
    expected_chunks = obs_descriptor.chunks + grid_tiles
    expected_emitted_slots = tuple(range(num_context_chunks, num_context_chunks + len(grid_tiles)))
    return pred_descriptor.chunks == expected_chunks and pred_descriptor.emitted_slots == expected_emitted_slots


def _grid_position_at_or_after(offset_seconds: float, prediction_video_offsets: tuple[float, ...]) -> int:
    """Position of the first grid entry at or after `offset_seconds`, mirroring the data layer's ceil snap."""
    for position, grid_offset in enumerate(prediction_video_offsets):
        if grid_offset >= offset_seconds - OFFSET_EPSILON:
            return position
    raise ValueError(f"Descriptor offset {offset_seconds}s lies beyond the prediction grid {prediction_video_offsets}.")


def _validate_chunk_lengths(descriptors: tuple[VaeEncodeDescriptor, ...], ds: int) -> None:
    for descriptor in descriptors:
        for chunk in descriptor.chunks[1:]:
            if len(chunk) != ds:
                raise ValueError(
                    f"Every chunk after the first must contain exactly vae_temporal_downsample_factor={ds} "
                    f"offsets (the causal VAE emits one latent per ds frames after the first); got {chunk} in "
                    f"{descriptor}."
                )


def _validate_obs_descriptors(obs_descriptors: tuple[VaeEncodeDescriptor, ...]) -> None:
    if not obs_descriptors:
        raise ValueError("obs_latent_descriptors must be non-empty.")
    for descriptor in obs_descriptors:
        if not all(is_history_offset(offset) for offset in descriptor.input_offsets):
            raise ValueError(f"obs_latent_descriptors must reference only history offsets (<= 0.0); got {descriptor}.")
    anchor_chunk = obs_descriptors[-1].emitted_chunks[-1]
    if not is_anchor_offset(max(anchor_chunk)):
        raise ValueError(
            "The last emitted obs latent must cover offset 0.0: it sits RoPE-adjacent to the first video "
            f"token and anchors the observation at the current step; got covered offsets {anchor_chunk}."
        )


def _validate_pred_descriptors(
    pred_descriptors: tuple[VaeEncodeDescriptor, ...], prediction_video_offsets: tuple[float, ...]
) -> None:
    if not pred_descriptors:
        raise ValueError("pred_latent_descriptors must be non-empty when set.")
    for descriptor in pred_descriptors:
        for chunk in descriptor.emitted_chunks:
            if any(is_history_offset(offset) for offset in chunk):
                raise ValueError(
                    "pred_latent_descriptors emitted chunks must cover only future offsets (> 0.0) so no "
                    f"flow-matching target mixes known and predicted content; got covered offsets {chunk}."
                )
        # Resolving every future offset now raises if one lies beyond the grid, and catches
        # distinct offsets snapping onto the same grid frame.
        resolved_positions = [
            _grid_position_at_or_after(offset, prediction_video_offsets)
            for offset in descriptor.input_offsets
            if not is_history_offset(offset)
        ]
        if any(later <= earlier for earlier, later in itertools.pairwise(resolved_positions)):
            raise ValueError(
                f"Descriptor offsets snap up onto the prediction grid, and two offsets of {descriptor} "
                f"resolve to the same or out-of-order grid frames (resolved positions {resolved_positions}; "
                f"grid {prediction_video_offsets}). Space the offsets at least one grid step apart."
            )


def _history_offsets(
    obs_descriptors: tuple[VaeEncodeDescriptor, ...], pred_descriptors: tuple[VaeEncodeDescriptor, ...] | None
) -> tuple[float, ...]:
    offsets = {offset for descriptor in obs_descriptors for offset in descriptor.input_offsets}
    for descriptor in pred_descriptors or ():
        offsets.update(offset for offset in descriptor.input_offsets if is_history_offset(offset))
    return tuple(sorted(offsets))


@dataclasses.dataclass(frozen=True)
class LatentDescriptorLayout:
    """Descriptors resolved to gather positions in the loaded observation and prediction tensors."""

    obs_descriptors: tuple[VaeEncodeDescriptor, ...]
    pred_descriptors: tuple[VaeEncodeDescriptor, ...] | None
    # The `observation_video` loading contract: the view loads exactly these second-offsets,
    # ascending, 0.0 last. Union of the obs descriptors' offsets and the pred descriptors'
    # history context, so a pred encode gathers real history without duplicate frames. Not
    # snapped here; the data layer rounds them up (toward the anchor) onto the source grid.
    history_offsets: tuple[float, ...]
    # Per descriptor, time-axis positions into `observation_video`.
    obs_descriptor_windows: tuple[tuple[int, ...], ...]
    # Per descriptor, time-axis positions into `concat([observation_video, prediction_video])`;
    # future offsets snapped up onto `prediction_video_offsets`.
    pred_descriptor_windows: tuple[tuple[int, ...], ...] | None
    # Per emitted pred latent, in emission order: the `prediction_video` positions of its chunk
    # offsets (snapped up onto the grid, as above) and the grid offsets (seconds) at those
    # positions. Read by the pad and action-eligibility masks.
    pred_latent_covered_positions: tuple[tuple[int, ...], ...] | None
    pred_latent_covered_offsets: tuple[tuple[float, ...], ...] | None

    @classmethod
    def resolve(
        cls,
        *,
        obs_descriptors: tuple[VaeEncodeDescriptor, ...],
        pred_descriptors: tuple[VaeEncodeDescriptor, ...] | None,
        prediction_video_offsets: tuple[float, ...],
        vae_temporal_downsample_factor: int,
    ) -> LatentDescriptorLayout:
        """Validate the descriptors against each other and the grid, then resolve their positions."""
        _validate_chunk_lengths(obs_descriptors + (pred_descriptors or ()), vae_temporal_downsample_factor)
        _validate_obs_descriptors(obs_descriptors)
        history_offsets = _history_offsets(obs_descriptors, pred_descriptors)
        position_by_history_offset = {offset: position for position, offset in enumerate(history_offsets)}
        obs_windows = tuple(
            tuple(position_by_history_offset[offset] for offset in descriptor.input_offsets)
            for descriptor in obs_descriptors
        )
        pred_windows = None
        covered_positions = None
        covered_offsets = None
        if pred_descriptors is not None:
            _validate_pred_descriptors(pred_descriptors, prediction_video_offsets)

            def combined_tensor_position(offset: float) -> int:
                """Position along time in `concat([observation_video, prediction_video])`."""
                if is_history_offset(offset):
                    return position_by_history_offset[offset]
                return len(history_offsets) + _grid_position_at_or_after(offset, prediction_video_offsets)

            pred_windows = tuple(
                tuple(combined_tensor_position(offset) for offset in descriptor.input_offsets)
                for descriptor in pred_descriptors
            )
            covered_positions = tuple(
                tuple(_grid_position_at_or_after(offset, prediction_video_offsets) for offset in chunk)
                for descriptor in pred_descriptors
                for chunk in descriptor.emitted_chunks
            )
            covered_offsets = tuple(
                tuple(prediction_video_offsets[position] for position in chunk) for chunk in covered_positions
            )
        return cls(
            obs_descriptors=obs_descriptors,
            pred_descriptors=pred_descriptors,
            history_offsets=history_offsets,
            obs_descriptor_windows=obs_windows,
            pred_descriptor_windows=pred_windows,
            pred_latent_covered_positions=covered_positions,
            pred_latent_covered_offsets=covered_offsets,
        )

    @property
    def num_obs_latents(self) -> int:
        return sum(len(descriptor.emitted_slots) for descriptor in self.obs_descriptors)

    @property
    def num_pred_latents(self) -> int | None:
        """Emitted pred-latent count, or None without prediction descriptors."""
        if self.pred_descriptors is None:
            return None
        return sum(len(descriptor.emitted_slots) for descriptor in self.pred_descriptors)
