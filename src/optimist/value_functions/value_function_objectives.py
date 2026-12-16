"""Unified value function training objectives."""

import jax.numpy as jnp

from optimist.value_functions import hl_gauss as _hl_gauss
from optimist.value_functions.base_value_functions import Transition
from optimist.value_functions.heads import CategoricalHead
from optimist.value_functions.heads import ValueHead
from optimist_core import array_typing as at


def _compute_value_loss(head: ValueHead, features: at.Array, target: at.Array) -> at.Array:
    """Per-sample loss of `head` (regression or HL-Gauss categorical) against `target`."""
    if isinstance(head, CategoricalHead):
        logits = head.compute_logits(features)
        return _hl_gauss.hl_gauss_loss(logits, target, head.v_min, head.v_max, head.sigma)
    return jnp.square(head(features) - target)


def mc_objective(
    head: ValueHead,
    transition: Transition,
) -> tuple[at.Array, dict[str, at.Array]]:
    """Regress the joint model's Q readout against the Monte Carlo return."""
    features = transition.action_value_token
    if features is None:
        raise ValueError("MCValueFunction requires the joint model's action_value_token.")
    if transition.mc_return is None:
        raise ValueError("MCValueFunction requires mc_return.")
    loss = _compute_value_loss(head, features, transition.mc_return)

    pred = head(features)
    return_error = pred - transition.mc_return

    info = {
        "predicted_value_mean": jnp.mean(pred),
        "predicted_value_std": jnp.std(pred),
        "target_value_mean": jnp.mean(transition.mc_return),
        "target_value_std": jnp.std(transition.mc_return),
        "avg_pred_minus_mc": jnp.mean(return_error),
        "mc_mse": jnp.mean(return_error**2),
    }
    return loss, info
