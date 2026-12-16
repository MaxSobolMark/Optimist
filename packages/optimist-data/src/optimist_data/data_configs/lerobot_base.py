"""Shared base class for LeRobot-loader factories with filesystem dataset discovery."""

import abc
from collections.abc import Sequence
import dataclasses
from typing import ClassVar, Literal, Self

import optimist_core.image_view_config as image_view_config
from optimist_data.data_config import DataConfigFactory
import optimist_data.lerobot_rl_dataset as lerobot_rl_dataset

# Non-task "subtask" instructions to drop across all RoboCOIN / AgiBot-World
# training data: reset poses, waist rotations, chassis moves, static / end / abnormal
# markers, and the AgiBot World flyer family. The match is exact, so both observed
# casings/punctuations are listed. Applied as the default `skip_subtask_instructions`
# for every RoboCOIN / AgiBot config; override with `skip_subtask_instructions=()` to
# keep them.
SKIP_SUBTASK_INSTRUCTIONS: tuple[str, ...] = (
    # Every flyer-distribution instruction in AgiBot World 2026 (tasks task_3777, task_4053 and
    # task_4542). Flyer episodes are filmed handing flyers to customers, so people move through
    # the camera view, and video prediction trained on them synthesizes spurious people in the
    # background.
    "Handing out flyers.",
    "Hold flyers with the right arm.",
    "Hold the flyer with the right arm.",
    "Right arm distributes flyers",
    "Right arm hands flyer to customer",
    "Right arm holding a flyer.",
    "Right arm holding flyers.",
    "Right arm holds flyer",
    "Right arm passes flyer to client",
    "Right arm passes flyer to customer",
    "Right arm passes the held flyer to customer",
    "Right arm picks up flyer",
    "Right hand holding flyers.",
    "The right arm hands the flyer to the customer.",
    "The right arm holds a leaflet.",
    "The right arm passes the flyer to the customer.",
    "Waist rotation.",
    "End",
    "Static",
    "end",
    "Twist the waist.",
    "Rotate the waist.",
    "Adjust to reset pose",
    "Adjust reset posture.",
    "Move the chassis.",
    "Mobile chassis.",
    "Adjust the reset position.",
    "abnormal",
    "Abnormal",
)


def select_policy_input_image_views(
    image_views: Sequence[image_view_config.ImageViewConfig],
    output_keys: Sequence[str],
) -> tuple[image_view_config.ImageViewConfig, ...]:
    """Return the image-view definitions named by `output_keys`, in that order."""
    duplicate_keys = sorted(key for key in set(output_keys) if output_keys.count(key) > 1)
    if duplicate_keys:
        raise ValueError(f"Policy input image-view keys must be unique; duplicates: {duplicate_keys}.")

    selected_views: list[image_view_config.ImageViewConfig] = []
    missing_keys: list[str] = []
    ambiguous_keys: list[str] = []
    for key in output_keys:
        matching_views = [view for view in image_views if view.output_key == key]
        if not matching_views:
            missing_keys.append(key)
        elif len(matching_views) > 1:
            ambiguous_keys.append(key)
        else:
            selected_views.append(matching_views[0])
    if missing_keys:
        raise ValueError(
            f"Policy input image views {missing_keys} are not defined; "
            f"available views: {sorted(view.output_key for view in image_views)}."
        )
    if ambiguous_keys:
        raise ValueError(f"Policy input image views must resolve uniquely; ambiguous keys: {ambiguous_keys}.")
    return tuple(selected_views)


@dataclasses.dataclass(frozen=True)
class DiscoverableLeRobotDataConfig(DataConfigFactory):
    """LeRobot-loader factory whose dataset list is either given explicitly or discovered.

    Subclasses implement `resolve_datasets()` with their dataset-specific discovery
    walk. Subclasses that add their own `__post_init__` checks must call
    `super().__post_init__()` first.
    """

    # Stable source identifier used to select a leaf from a standalone or joint factory. `repo_id`
    # is instead the factory's default asset and norm-stats namespace; actual repositories are in
    # `datasets`.
    dataset_kind: ClassVar[str]

    # LeRobot datasets to sample from. Each spec points at a LeRobot repo/root.
    datasets: Sequence[lerobot_rl_dataset.LeRobotDatasetSpec] = ()

    # Alternative to `datasets`: when set, the dataset list is built lazily
    # inside `create()` by walking the dataset-specific directory layout. A
    # local directory or a `gs://` URI, walked and read through `etils.epath`.
    discover_root: str | None = None
    # Per-task deterministic split. "all" keeps every episode; "train"/"val"
    # use the dataset-specific holdout carve-out.
    discover_split: Literal["train", "val", "all"] = "all"

    # Exact subtask-instruction strings to drop from training (see
    # SKIP_SUBTASK_INSTRUCTIONS). Defaults to the shared blocklist so every
    # RoboCOIN / AgiBot config skips them; set to () to keep them.
    skip_subtask_instructions: tuple[str, ...] = SKIP_SUBTASK_INSTRUCTIONS

    # Exact subtask-instruction strings to restrict training to. Empty keeps everything.
    keep_subtask_instructions: tuple[str, ...] = ()

    # Drop start frames whose whole action chunk is motionless. Off by default: it changes which
    # transitions training sees, so enabling it also requires regenerating the shard-eligibility
    # sidecars and any rolling-fragment catalog built from them.
    static_clip_filter: lerobot_rl_dataset.StaticClipFilter | None = None

    # Output keys of image views passed directly to the policy. Leave empty for positional-camera
    # policies.
    policy_input_image_view_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate that exactly one of `datasets` / `discover_root` is set and `discover_split` is valid."""
        if not self.datasets and self.discover_root is None:
            raise ValueError(f"{type(self).__name__} requires either `datasets` or `discover_root` to be set.")
        if self.datasets and self.discover_root is not None:
            raise ValueError(f"{type(self).__name__}: set exactly one of `datasets` or `discover_root`.")
        if self.discover_split not in ("train", "val", "all"):
            raise ValueError(f"discover_split must be 'train' / 'val' / 'all'; got {self.discover_split!r}.")

    def with_full_discovery_scope(self) -> Self:
        """Return a factory that discovers the entire configured split."""
        return self

    def resolve_policy_input_image_views(
        self, image_views: Sequence[image_view_config.ImageViewConfig]
    ) -> tuple[image_view_config.ImageViewConfig, ...]:
        """Resolve this factory's explicit policy-input contract against its source-specific views."""
        return select_policy_input_image_views(image_views, self.policy_input_image_view_keys)

    def with_composite_video_root(self, root: str) -> Self:
        """Return a factory using `root` for composite videos, if supported."""
        raise ValueError(f"{type(self).__name__} does not support a separate composite-video root.")

    def resolve_explicit_dataset(self, repo_id: str, root: str | None) -> lerobot_rl_dataset.LeRobotDatasetSpec:
        """Build the dataset spec for one explicitly named repository."""
        return lerobot_rl_dataset.LeRobotDatasetSpec(
            name=f"{self.dataset_kind}/{repo_id}",
            repo_id=repo_id,
            weight=1.0,
            root=root,
        )

    @abc.abstractmethod
    def resolve_datasets(self) -> Sequence[lerobot_rl_dataset.LeRobotDatasetSpec]:
        """Return `datasets` directly, or run discovery against `discover_root`."""
