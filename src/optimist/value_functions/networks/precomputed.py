"""Shape and horizon of the joint model's value readouts."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class PrecomputedFeaturesNetworkConfig:
    """Describe the readouts the backbone passes to the heads via `Transition`.

    `feature_dim` sets the input width of each head. `action_horizon` counts the
    discount steps to the successor for IQL, including when Q reads future video.
    """

    feature_dim: int
    action_horizon: int
    action_conditioned: bool = True
