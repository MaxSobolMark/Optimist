"""The data a rolling-fragment catalog covers and how its sampler weights it.

`DatasetMix` is what the catalog builders and the source checks read of a training run: the data factory, the data
config it resolves to for the model, the action horizon, and the run's upsampling and dataset balance
(`RollingFragmentUpsampling`, `RollingFragmentDatasetBalance`). A training config gives its own through
`training.data_loader.dataset_mix`.
"""

from collections.abc import Sequence
import dataclasses

from optimist_data import data_config as _config_core


def validate_rolling_fragment_frame_contract(data: _config_core.DataConfigFactory) -> None:
    """Check each rolling-fragment source's image views.

    Fragments stage the source MP4 whole and decode every view from it on the ordinary path, so the
    observation view may span history; each source needs exactly the observation and prediction views.
    """
    sub_datasets = tuple(getattr(data, "sub_datasets", ()))
    if sub_datasets:
        sources = tuple(
            (f"sub-dataset {source_index} ({type(sub_spec.factory).__name__})", sub_spec.factory)
            for source_index, sub_spec in enumerate(sub_datasets)
        )
    else:
        sources = ((type(data).__name__, data),)
    for source_name, source in sources:
        raw_view_keys = tuple(view.output_key for view in getattr(source, "image_views", ()))
        if set(raw_view_keys) != {"observation_video", "prediction_video"}:
            raise ValueError(
                "Rolling fragments require exactly the observation_video and prediction_video raw views; "
                f"{source_name} resolves to {raw_view_keys}."
            )


@dataclasses.dataclass(frozen=True)
class RollingFragmentUpsampling:
    """Extra rolling-fragment catalog copies of the eligible starts inside listed windows.

    `windows_path` is a JSON file `{"version": 1, "windows": [...]}`. Each window names a `repo_id`, a
    positional `episode_position` with its `episode_length` (checked against the live metadata), and an
    inclusive range of episode-local start frames, `first_start` to `last_start`. A window may also name its
    dataset spec in `source_name`, which it must do when several catalog sources read its repo. A source's windows are
    unioned per episode and intersected with its eligible starts, and the selected starts are added to the
    catalog `num_extra_copies` more times, so an epoch draws each of them `num_extra_copies + 1` times.
    """

    windows_path: str
    num_extra_copies: int

    def __post_init__(self) -> None:
        if not self.windows_path:
            raise ValueError("RollingFragmentUpsampling.windows_path must be set.")
        if type(self.num_extra_copies) is not int or self.num_extra_copies <= 0:
            raise ValueError(f"num_extra_copies must be a positive integer, got {self.num_extra_copies!r}.")


@dataclasses.dataclass(frozen=True)
class RollingFragmentDatasetBalance:
    """Thins each top-level sub-dataset's eligible starts in the rolling-fragment catalog so that sub-dataset d
    supplies a share of samples proportional to w_d * N_d^exponent, N_d being its eligible starts and w_d its weight.

    Each start is kept independently with its sub-dataset's probability (frames stay equally likely inside it),
    w_d * N_d^(exponent - 1) relative to the sub-dataset with the highest rate, which keeps all of its starts; no start
    is duplicated, and the shares hold in expectation. Adjacent starts overlap almost entirely, so thinning removes
    little distinct content. With equal weights, exponent 1 keeps every start and 0 gives every sub-dataset the same
    share.
    """

    exponent: float
    seed: int = 0
    # One weight per top-level sub-dataset, in `data.sub_datasets` order. None weighs every sub-dataset the same.
    sub_dataset_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.exponent <= 1.0:
            raise ValueError(f"RollingFragmentDatasetBalance.exponent must lie in [0, 1], got {self.exponent!r}.")
        if self.sub_dataset_weights is not None and not all(weight > 0 for weight in self.sub_dataset_weights):
            raise ValueError(
                f"RollingFragmentDatasetBalance.sub_dataset_weights must be positive, got {self.sub_dataset_weights!r}."
            )


@dataclasses.dataclass(frozen=True)
class DatasetMix:
    """What a rolling-fragment catalog is built from and checked against.

    `factory` is the run's data factory and `data_config` what it resolves to for the model, without norm stats (its
    sources, views and specs). `name` names the run in messages. `upsampling` and `dataset_balance` weight the
    catalog's transitions as the run's sampler does.
    """

    name: str
    factory: _config_core.DataConfigFactory
    data_config: _config_core.DataConfig
    action_horizon: int
    upsampling: RollingFragmentUpsampling | Sequence[RollingFragmentUpsampling] | None = None
    dataset_balance: RollingFragmentDatasetBalance | None = None
