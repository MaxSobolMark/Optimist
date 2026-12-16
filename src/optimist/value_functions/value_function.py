"""Value heads for Monte Carlo regression and implicit Q-learning on joint-model readouts."""

from __future__ import annotations

import dataclasses
from typing import override

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from optimist.value_functions import value_function_objectives as _objectives
from optimist.value_functions.base_value_functions import BaseValueFunction
from optimist.value_functions.base_value_functions import BaseValueFunctionConfig
from optimist.value_functions.base_value_functions import Transition
from optimist.value_functions.base_value_functions import bootstrap_mask
from optimist.value_functions.heads import HeadConfig
from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.heads import ValueHead
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist_core import array_typing as at


@dataclasses.dataclass(frozen=True)
class ValueFunctionConfig(BaseValueFunctionConfig):
    """Configure the input readouts and prediction head shared by both objectives."""

    network_config: PrecomputedFeaturesNetworkConfig
    head_config: HeadConfig

    @property
    def action_horizon(self) -> int | None:
        """Return action_horizon if action-conditioned, else None."""
        if not self.network_config.action_conditioned:
            return None
        return self.network_config.action_horizon


@dataclasses.dataclass(frozen=True)
class MCValueFunctionConfig(ValueFunctionConfig):
    """Monte-Carlo value function config.

    Uses mc_return from transitions as target.
    """

    @override
    def create(self, rng: at.KeyArrayLike) -> MCValueFunction:
        rng = jax.random.key(rng) if isinstance(rng, int) else rng
        # Reserve the first split to preserve head initialization for existing seeds.
        _, head_rng = jax.random.split(rng)
        return MCValueFunction(head=self.head_config.create(self.network_config.feature_dim, head_rng))


@dataclasses.dataclass(frozen=True)
class IQLReadoutValueFunctionConfig(ValueFunctionConfig):
    """Implicit Q-learning on the readouts of a model's value experts.

    The model supplies four readouts per transition (`Transition.action_value_token`, `state_value_token`,
    `target_action_value_token`, `next_state_value_token`); this value function owns only the heads that turn them
    into values. `network_config` is a `PrecomputedFeaturesNetworkConfig` whose `action_horizon` is the number of
    discount steps from a transition's state to its successor: the bootstrap is discounted by
    `discount ** action_horizon`, which must be the discount the data's rewards apply over a transition.

    Attributes:
        expectile: The expectile of the target Q that the state value regresses to (0.5 is its mean).
        discount: Discount per step of `network_config.action_horizon`.
        target_decay: Polyak decay of the target Q head; the model moves its target Q expert with the same decay.
    """

    expectile: float = 0.7
    discount: float = 0.99
    target_decay: float = 0.995

    def __post_init__(self) -> None:
        if not isinstance(self.head_config, RegressionHeadConfig):
            raise ValueError(
                "IQLReadoutValueFunctionConfig's expectile loss needs scalar heads (RegressionHeadConfig)."
            )
        if not 0.0 < self.expectile < 1.0:
            raise ValueError(f"expectile must lie in (0, 1), got {self.expectile}.")
        if not 0.0 < self.target_decay < 1.0:
            raise ValueError(f"target_decay must lie in (0, 1), got {self.target_decay}.")

    @override
    def create(self, rng: at.KeyArrayLike) -> IQLReadoutValueFunction:
        rng = jax.random.key(rng) if isinstance(rng, int) else rng
        # Keep the Q and V keys at the same positions as the original initialization.
        _, q_head_rng, v_head_rng = jax.random.split(rng, 3)
        feature_dim = self.network_config.feature_dim
        return IQLReadoutValueFunction(
            action_horizon=self.network_config.action_horizon,
            head=self.head_config.create(feature_dim, q_head_rng),
            v_head=self.head_config.create(feature_dim, v_head_rng),
            # The same RNG as the Q head, so the target starts as its copy.
            target_q_readout_head=self.head_config.create(feature_dim, q_head_rng),
            expectile=self.expectile,
            discount=self.discount,
            target_decay=self.target_decay,
        )


class ValueFunction(BaseValueFunction):
    """Score the backbone's readout with the online head."""

    head: ValueHead

    def __init__(self, head: ValueHead):
        super().__init__()
        self.head = head

    @override
    def value_from_features(self, features: at.Float[at.Array, "*b d"]) -> at.Float[at.Array, "*b"]:
        return self.head(features)


class MCValueFunction(ValueFunction):
    """Monte-Carlo value function."""

    @override
    def compute_loss(
        self,
        transition: Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        del train, rng
        return _objectives.mc_objective(self.head, transition)


class IQLReadoutValueFunction(ValueFunction):
    """Implicit Q-learning on readouts the model computes (see `IQLReadoutValueFunctionConfig`).

    `head` is the Q head, so `value_from_features` scores a Q readout. With Q the Q head's score of the Q readout, V
    the state value, Q̄ the Polyak target, s' the successor state and `action_horizon` steps to the successor,

        Q loss = (Q - stop_gradient(reward + discount ** action_horizon * (1 - termination) * V(s'))) ** 2
        V loss = |expectile - 1[Q̄ < V]| * (Q̄ - V) ** 2
    """

    action_horizon: int
    v_head: ValueHead
    target_q_readout_head: ValueHead
    expectile: float
    discount: float
    target_decay: float

    def __init__(
        self,
        action_horizon: int,
        head: ValueHead,
        v_head: ValueHead,
        target_q_readout_head: ValueHead,
        expectile: float,
        discount: float,
        target_decay: float,
    ):
        super().__init__(head=head)
        self.action_horizon = action_horizon
        self.v_head = v_head
        self.target_q_readout_head = target_q_readout_head
        self.expectile = expectile
        self.discount = discount
        self.target_decay = target_decay

    @override
    def compute_loss(
        self,
        transition: Transition,
        *,
        train: bool = False,
        rng: at.KeyArrayLike | None = None,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        del train, rng
        if (
            transition.action_value_token is None
            or transition.state_value_token is None
            or transition.target_action_value_token is None
            or transition.next_state_value_token is None
        ):
            raise ValueError("IQLReadoutValueFunction needs the Q, V, target Q and successor V readouts.")
        q_value = self.head(transition.action_value_token)
        state_value = self.v_head(transition.state_value_token)
        target_q_value = jax.lax.stop_gradient(self.target_q_readout_head(transition.target_action_value_token))
        next_state_value = jax.lax.stop_gradient(self.v_head(transition.next_state_value_token))

        continues = bootstrap_mask(transition)
        q_target = transition.reward + self.discount**self.action_horizon * continues * next_state_value
        q_loss = jnp.square(q_value - q_target)
        value_gap = target_q_value - state_value
        v_loss = jnp.where(value_gap > 0, self.expectile, 1.0 - self.expectile) * jnp.square(value_gap)

        mask = (
            jnp.ones_like(q_loss)
            if transition.value_loss_mask is None
            else transition.value_loss_mask.astype(q_loss.dtype)
        )

        def masked_mean(values: at.Float[at.Array, "*b"], weights: at.Float[at.Array, "*b"]) -> at.Float[at.Array, ""]:
            return jnp.sum(values * weights) / jnp.maximum(jnp.sum(weights), 1.0)

        info = {
            "q_loss": masked_mean(q_loss, mask),
            "v_loss": masked_mean(v_loss, mask),
            "q_mean": masked_mean(q_value, mask),
            "v_mean": masked_mean(state_value, mask),
            "target_q_mean": masked_mean(target_q_value, mask),
            "next_v_mean": masked_mean(next_state_value, mask * continues),
            "q_target_mean": masked_mean(q_target, mask),
            "q_minus_target_q": masked_mean(q_value - target_q_value, mask),
            "terminal_fraction": masked_mean(1.0 - continues, mask),
        }
        if transition.goal_relabelled is not None:
            goal_relabelled = transition.goal_relabelled.astype(q_loss.dtype)
            relabelled_weight = mask * goal_relabelled
            own_goal_weight = mask - relabelled_weight
            info.update(
                {
                    "relabelled_fraction": masked_mean(goal_relabelled, mask),
                    "q_mean_relabelled": masked_mean(q_value, relabelled_weight),
                    "q_mean_own_goal": masked_mean(q_value, own_goal_weight),
                    "v_mean_relabelled": masked_mean(state_value, relabelled_weight),
                    "v_mean_own_goal": masked_mean(state_value, own_goal_weight),
                    "next_v_mean_relabelled": masked_mean(next_state_value, relabelled_weight),
                }
            )
            if transition.mc_return is not None:
                info["q_minus_mc_return_own_goal_mse"] = masked_mean(
                    jnp.square(q_value - transition.mc_return), own_goal_weight
                )
        return q_loss + v_loss, info

    @override
    def post_step_update(self) -> None:
        _polyak_update(self.target_q_readout_head, self.head, 1.0 - self.target_decay)


def _polyak_update(target_module: nnx.Module, online_module: nnx.Module, tau: float) -> None:
    """Polyak averaging: target = tau * online + (1 - tau) * target."""
    target_state = nnx.state(target_module)
    online_state = nnx.state(online_module)
    new_target_state = jax.tree.map(
        lambda t, o: tau * o + (1.0 - tau) * t,
        target_state,
        online_state,
    )
    nnx.update(target_module, new_target_state)
