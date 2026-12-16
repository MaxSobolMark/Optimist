import pytest

from optimist.video_prediction import latent_descriptors as _descriptors


def _quarter_second_grid(num_frames: int) -> tuple[float, ...]:
    """Prediction offsets 0.25 s apart: frame i sits at 0.25 * (i + 1) s."""
    return tuple(round(0.25 * (index + 1), 4) for index in range(num_frames))


def _quarter_second_frames(*frame_indices: int) -> tuple[float, ...]:
    """Offsets of the given frame indices on a 0.25 s grid (negative indices are history)."""
    return tuple(round(index * 0.25, 4) for index in frame_indices)


class TestVaeEncodeDescriptor:
    def test_flattens_input_offsets_and_selects_emitted_chunks(self):
        descriptor = _descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(1, 0))
        assert descriptor.input_offsets == (-1.0, -0.75, -0.5, -0.25, 0.0)
        assert descriptor.emitted_chunks == ((-0.75, -0.5, -0.25, 0.0), (-1.0,))

    @pytest.mark.parametrize(
        ("chunks", "emitted_slots", "match"),
        [
            ((), (0,), "non-empty"),
            (((0.0,), ()), (0,), "all be non-empty"),
            (((0.0, 0.25),), (0,), "exactly one offset"),
            (((0.0,), (0.25, 0.25)), (1,), "strictly increasing"),
            (((0.5,), (0.25,)), (1,), "strictly increasing"),
            (((0.0,),), (), "emitted_slots must be non-empty"),
            (((0.0,), (0.25,)), (1, 1), "must not repeat"),
            (((0.0,),), (1,), "emitted_slots must be in"),
        ],
    )
    def test_rejects_malformed_partitions(self, chunks, emitted_slots, match):
        with pytest.raises(ValueError, match=match):
            _descriptors.VaeEncodeDescriptor(chunks=chunks, emitted_slots=emitted_slots)


_ANCHORED_OBS_CHUNKS = (
    _quarter_second_frames(-8),
    _quarter_second_frames(-7, -6, -5, -4),
    _quarter_second_frames(-3, -2, -1, 0),
)
_ANCHORED_PRED_TILES = tuple(_quarter_second_frames(*range(start, start + 4)) for start in (1, 5, 9, 13))
_ANCHORED_GRID = _quarter_second_grid(16)


class TestPredDescriptorsContinueObsEncode:
    def _continues(self, obs_descriptors, pred_descriptors, grid=_ANCHORED_GRID):
        return _descriptors.pred_descriptors_continue_obs_encode(obs_descriptors, pred_descriptors, grid, 4)

    def _obs(self, emitted_slots=(0, 1, 2)):
        return (_descriptors.VaeEncodeDescriptor(chunks=_ANCHORED_OBS_CHUNKS, emitted_slots=emitted_slots),)

    def _pred(self, tiles=_ANCHORED_PRED_TILES, emitted_slots=(3, 4, 5, 6)):
        return (_descriptors.VaeEncodeDescriptor(chunks=(*_ANCHORED_OBS_CHUNKS, *tiles), emitted_slots=emitted_slots),)

    def test_anchored_recipe_continues_the_observation_encode(self):
        assert self._continues(self._obs(), self._pred())

    def test_default_obs_descriptor_with_the_joint_encode_is_a_continuation(self):
        joint = (_descriptors.VaeEncodeDescriptor(chunks=((0.0,), *_ANCHORED_PRED_TILES), emitted_slots=(1, 2, 3, 4)),)
        assert self._continues(_descriptors.DEFAULT_OBS_LATENT_DESCRIPTORS, joint)

    def test_observation_encode_must_emit_every_slot(self):
        assert not self._continues(self._obs(emitted_slots=(1, 2)), self._pred())

    def test_prediction_encode_must_tile_the_whole_grid(self):
        assert not self._continues(self._obs(), self._pred(tiles=_ANCHORED_PRED_TILES[:2], emitted_slots=(3, 4)))

    @pytest.mark.parametrize("emitted_slots", [(3, 4, 5), (2, 3, 4, 5, 6)])
    def test_prediction_encode_must_emit_exactly_the_grid_tiles(self, emitted_slots):
        assert not self._continues(self._obs(), self._pred(emitted_slots=emitted_slots))

    def test_rejects_multiple_descriptors_on_either_side(self):
        two_obs = (
            _descriptors.VaeEncodeDescriptor(chunks=_ANCHORED_OBS_CHUNKS[:1], emitted_slots=(0,)),
            *self._obs(),
        )
        assert not self._continues(two_obs, self._pred())
        two_pred = (*self._pred(), *self._pred())
        assert not self._continues(self._obs(), two_pred)


class TestLatentDescriptorLayout:
    def _resolve(self, obs_descriptors=_descriptors.DEFAULT_OBS_LATENT_DESCRIPTORS, pred_descriptors=None, grid=None):
        return _descriptors.LatentDescriptorLayout.resolve(
            obs_descriptors=obs_descriptors,
            pred_descriptors=pred_descriptors,
            prediction_video_offsets=_quarter_second_grid(8) if grid is None else grid,
            vae_temporal_downsample_factor=4,
        )

    def test_default_layout_loads_only_the_anchor_frame(self):
        layout = self._resolve()
        assert layout.history_offsets == (0.0,)
        assert layout.obs_descriptor_windows == ((0,),)
        assert layout.num_obs_latents == 1
        assert layout.num_pred_latents is None
        assert layout.pred_descriptor_windows is None
        assert layout.pred_latent_covered_positions is None

    def test_history_offsets_are_the_union_over_obs_and_pred_context(self):
        obs = (
            _descriptors.VaeEncodeDescriptor(chunks=((-1.5,), (-1.0, -0.75, -0.5, 0.0)), emitted_slots=(1,)),
            _descriptors.VaeEncodeDescriptor(chunks=((0.0,),), emitted_slots=(0,)),
        )
        pred = (_descriptors.VaeEncodeDescriptor(chunks=((-0.25,), (0.25, 0.5, 0.75, 1.0)), emitted_slots=(1,)),)
        layout = self._resolve(obs, pred)
        assert layout.history_offsets == (-1.5, -1.0, -0.75, -0.5, -0.25, 0.0)
        assert layout.obs_descriptor_windows == ((0, 1, 2, 3, 5), (5,))
        # The history context frame is gathered from the obs tensor; future frames follow it.
        assert layout.pred_descriptor_windows == ((4, 6, 7, 8, 9),)
        assert layout.num_obs_latents == 2
        assert layout.num_pred_latents == 1

    def test_future_offsets_snap_up_onto_the_grid(self):
        pred = (_descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.3, 0.6, 1.1, 1.6)), emitted_slots=(1,)),)
        layout = self._resolve(pred_descriptors=pred)
        # 0.3 -> 0.5 (grid position 1), 0.6 -> 0.75 (2), 1.1 -> 1.25 (4), 1.6 -> 1.75 (6); the
        # single history frame occupies combined position 0.
        assert layout.pred_descriptor_windows == ((0, 2, 3, 5, 7),)
        assert layout.pred_latent_covered_positions == ((1, 2, 4, 6),)
        assert layout.pred_latent_covered_offsets == ((0.5, 0.75, 1.25, 1.75),)

    def test_anchored_history_layout(self):
        obs = (_descriptors.VaeEncodeDescriptor(chunks=_ANCHORED_OBS_CHUNKS, emitted_slots=(0, 1, 2)),)
        pred = (
            _descriptors.VaeEncodeDescriptor(
                chunks=(*_ANCHORED_OBS_CHUNKS, *_ANCHORED_PRED_TILES), emitted_slots=(3, 4, 5, 6)
            ),
        )
        layout = self._resolve(obs, pred, grid=_ANCHORED_GRID)
        assert layout.history_offsets == _quarter_second_frames(*range(-8, 1))
        assert layout.obs_descriptor_windows == (tuple(range(9)),)
        assert layout.pred_descriptor_windows == (tuple(range(25)),)
        assert layout.pred_latent_covered_positions == ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15))
        assert layout.num_obs_latents == 3
        assert layout.num_pred_latents == 4

    @pytest.mark.parametrize(
        ("obs_descriptors", "match"),
        [
            ((), "must be non-empty"),
            (
                (_descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.25, 0.5, 0.75, 1.0)), emitted_slots=(1,)),),
                "only history offsets",
            ),
            ((_descriptors.VaeEncodeDescriptor(chunks=((-0.5,),), emitted_slots=(0,)),), "must cover offset 0.0"),
            (
                (_descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.5, 0.0)), emitted_slots=(1,)),),
                "exactly vae_temporal_downsample_factor",
            ),
        ],
    )
    def test_rejects_obs_descriptors_that_break_the_anchor_contract(self, obs_descriptors, match):
        with pytest.raises(ValueError, match=match):
            self._resolve(obs_descriptors)

    @pytest.mark.parametrize(
        ("pred_descriptors", "match"),
        [
            ((), "must be non-empty"),
            (
                (_descriptors.VaeEncodeDescriptor(chunks=((-1.0,), (-0.75, -0.5, -0.25, 0.0)), emitted_slots=(1,)),),
                "only future offsets",
            ),
            (
                (_descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.25, 0.5, 0.75, 3.0)), emitted_slots=(1,)),),
                "beyond the prediction grid",
            ),
            (
                (_descriptors.VaeEncodeDescriptor(chunks=((0.0,), (0.1, 0.2, 0.75, 1.0)), emitted_slots=(1,)),),
                "same or out-of-order",
            ),
        ],
    )
    def test_rejects_pred_descriptors_the_grid_cannot_serve(self, pred_descriptors, match):
        with pytest.raises(ValueError, match=match):
            self._resolve(pred_descriptors=pred_descriptors)
