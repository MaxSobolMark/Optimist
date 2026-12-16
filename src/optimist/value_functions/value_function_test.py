"""Value readout initialization, loss and gradient checks."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optimist.models.model import Observation
from optimist.value_functions.base_value_functions import Transition
from optimist.value_functions.base_value_functions import bootstrap_mask
from optimist.value_functions.heads import CategoricalHeadConfig
from optimist.value_functions.heads import RegressionHeadConfig
from optimist.value_functions.networks.precomputed import PrecomputedFeaturesNetworkConfig
from optimist.value_functions.value_function import IQLReadoutValueFunction
from optimist.value_functions.value_function import IQLReadoutValueFunctionConfig
from optimist.value_functions.value_function import MCValueFunctionConfig


def make_observation(state: jnp.ndarray) -> Observation:
    return Observation(images={}, image_masks={}, state=state)


def make_transition(batch_size: int, state_dim: int, action_dim: int = 4) -> Transition:
    observation = make_observation(jnp.ones((batch_size, state_dim)))
    next_observation = make_observation(jnp.ones((batch_size, state_dim)))
    return Transition(
        observation=observation,
        action=jnp.ones((batch_size, action_dim)),
        reward=jnp.zeros(batch_size),
        next_observation=next_observation,
        next_action=jnp.ones((batch_size, action_dim)),
        mc_return=jnp.ones(batch_size) * 0.5,
        termination=jnp.zeros(batch_size, dtype=bool),
        truncation=jnp.zeros(batch_size, dtype=bool),
    )


def test_bootstrap_mask_excludes_only_terminations():
    transition = make_transition(batch_size=4, state_dim=2).replace(
        termination=jnp.array([False, True, False, True]),
        truncation=jnp.array([False, False, True, True]),
    )

    np.testing.assert_array_equal(bootstrap_mask(transition), np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32))


class TestHeads:
    def test_regression_head(self):
        config = RegressionHeadConfig()
        head = config.create(64, jax.random.key(0))

        features = jnp.eye(4, 64)
        head.linear.bias[...] = jnp.array([0.75])
        values = head(features)

        assert values.shape == (4,)
        np.testing.assert_allclose(values, np.asarray(head.linear.kernel[...])[:4, 0] + 0.75)

    def test_categorical_head(self):
        config = CategoricalHeadConfig(v_min=-10.0, v_max=10.0, num_bins=51)
        head = config.create(64, jax.random.key(0))

        features = jnp.eye(4, 64)
        head.linear.kernel[...] = jnp.zeros((64, 51)).at[0, 0].set(20).at[1, -1].set(20).at[2, 30].set(20)
        values = head(features)
        logits = head.compute_logits(features)

        assert values.shape == (4,)
        assert logits.shape == (4, 51)
        # Three nearly certain bins and a uniform distribution over the symmetric support.
        np.testing.assert_allclose(values, [-10.0, 10.0, 2.0, 0.0], atol=5e-6)


class TestMCValueFunction:
    def test_requires_readout_and_return(self):
        model = MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=8, action_horizon=1),
            head_config=RegressionHeadConfig(),
        ).create(jax.random.key(0))
        transition = make_transition(4, 10)
        with pytest.raises(ValueError, match="action_value_token"):
            model.compute_loss(transition)
        with pytest.raises(ValueError, match="mc_return"):
            model.compute_loss(transition.replace(action_value_token=jnp.ones((4, 8)), mc_return=None))

    @pytest.mark.parametrize(
        "head_config",
        [RegressionHeadConfig(), CategoricalHeadConfig(v_min=0.0, v_max=1.0, num_bins=51)],
        ids=["regression", "categorical"],
    )
    def test_loss_reads_the_precomputed_action_value_token(self, head_config):
        config = MCValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=8, action_horizon=1, action_conditioned=True),
            head_config=head_config,
        )
        model = config.create(jax.random.key(0))
        tokens = jax.random.normal(jax.random.key(1), (4, 8))
        returns = np.array([-0.3, 0.24, 0.67, 1.1], dtype=np.float32)
        transition = make_transition(4, 10).replace(action_value_token=tokens, mc_return=jnp.asarray(returns))

        loss, info = model.compute_loss(transition)

        # Existing seeds must initialize the same head, and each candidate must keep its own score.
        _, head_key = jax.random.split(jax.random.key(0))
        reference = head_config.create(8, head_key)
        np.testing.assert_allclose(
            model.value_from_features(tokens.reshape(2, 2, 8)), reference(tokens).reshape(2, 2), rtol=1e-5, atol=1e-6
        )

        assert loss.shape == (4,)
        np.testing.assert_allclose(
            float(info["predicted_value_mean"]), float(jnp.mean(model.value_from_features(tokens))), rtol=1e-5
        )
        # Compare each row and d(loss)/d(token) with an independent NumPy calculation. The two
        # out-of-range returns must clip for categorical targets and remain unbounded for regression.
        kernel = np.asarray(model.head.linear.kernel[...], dtype=np.float64)
        scores = np.asarray(tokens) @ kernel + np.asarray(model.head.linear.bias[...])
        if isinstance(head_config, RegressionHeadConfig):
            prediction = scores[:, 0]
            error = prediction - returns
            expected_loss = error**2
            score_gradient = 2 * error[:, None]
        else:
            centers = np.linspace(0, 1, 51)
            distance = centers - np.clip(returns[:, None], 0, 1)
            targets = np.exp(-0.5 * (distance / (0.75 / 51)) ** 2)
            targets /= targets.sum(axis=1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            prediction = probabilities @ centers
            expected_loss = -(targets * np.log(probabilities)).sum(axis=1)
            score_gradient = probabilities - targets

        def summed_loss(features):
            return model.compute_loss(transition.replace(action_value_token=features))[0].sum()

        np.testing.assert_allclose(loss, expected_loss, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(model.value_from_features(tokens), prediction, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(jax.grad(summed_loss)(tokens), score_gradient @ kernel.T, rtol=1e-5, atol=3e-6)


_IQL_READOUT_FEATURE_DIM = 6
_IQL_READOUT_STEPS = 3
_IQL_READOUT_DISCOUNT = 0.9


def _iql_readout_value_function() -> IQLReadoutValueFunction:
    config = IQLReadoutValueFunctionConfig(
        network_config=PrecomputedFeaturesNetworkConfig(
            feature_dim=_IQL_READOUT_FEATURE_DIM, action_horizon=_IQL_READOUT_STEPS
        ),
        head_config=RegressionHeadConfig(),
        expectile=0.7,
        discount=_IQL_READOUT_DISCOUNT,
        target_decay=0.75,
    )
    return config.create(jax.random.key(0))


def _iql_readout_transition() -> Transition:
    batch_size = 4
    keys = jax.random.split(jax.random.key(1), 4)
    tokens = [jax.random.normal(key, (batch_size, _IQL_READOUT_FEATURE_DIM)) for key in keys]
    return make_transition(batch_size=batch_size, state_dim=2).replace(
        reward=jnp.array([0.0, 0.5, 0.0, 1.0]),
        termination=jnp.array([False, True, False, True]),
        action_value_token=tokens[0],
        state_value_token=tokens[1],
        target_action_value_token=tokens[2],
        next_state_value_token=tokens[3],
    )


def test_iql_initialization_preserves_saved_heads_and_seed_order():
    value_function = _iql_readout_value_function()
    _, q_key, v_key = jax.random.split(jax.random.key(0), 3)
    params = nnx.state(value_function, nnx.Param).to_pure_dict()
    assert set(params) == {"head", "target_q_readout_head", "v_head"}
    # Recreate the expected checkpoint using independent freshly initialized heads.
    for name, key in (("head", q_key), ("target_q_readout_head", q_key), ("v_head", v_key)):
        reference = RegressionHeadConfig().create(_IQL_READOUT_FEATURE_DIM, key)
        expected = nnx.state(reference, nnx.Param).to_pure_dict()
        jax.tree.map(np.testing.assert_array_equal, params[name], expected)


def test_iql_readout_loss_is_the_q_regression_plus_the_expectile_state_value_loss():
    value_function = _iql_readout_value_function()
    # Make the target Q head differ from the Q head, so a mix-up of the two would show.
    nnx.update(
        value_function.target_q_readout_head,
        jax.tree.map(lambda leaf: leaf + 0.3, nnx.state(value_function.target_q_readout_head)),
    )
    transition = _iql_readout_transition()
    loss, info = value_function.compute_loss(transition)

    q_value = np.asarray(value_function.head(transition.action_value_token))
    state_value = np.asarray(value_function.v_head(transition.state_value_token))
    target_q_value = np.asarray(value_function.target_q_readout_head(transition.target_action_value_token))
    next_state_value = np.asarray(value_function.v_head(transition.next_state_value_token))
    continues = 1.0 - np.asarray(transition.termination, dtype=np.float32)
    q_target = np.asarray(transition.reward) + _IQL_READOUT_DISCOUNT**_IQL_READOUT_STEPS * continues * next_state_value
    value_gap = target_q_value - state_value
    expectile_weight = np.where(value_gap > 0, 0.7, 0.3)
    np.testing.assert_allclose(
        np.asarray(loss), (q_value - q_target) ** 2 + expectile_weight * value_gap**2, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(float(info["q_target_mean"]), q_target.mean(), rtol=1e-5)
    np.testing.assert_allclose(float(info["terminal_fraction"]), 0.5)
    assert "relabelled_fraction" not in info


def test_iql_readout_loss_sends_no_gradient_through_its_targets():
    value_function = _iql_readout_value_function()
    transition = _iql_readout_transition()

    def loss_of_tokens(target_action_value_token, next_state_value_token):
        loss, _ = value_function.compute_loss(
            transition.replace(
                target_action_value_token=target_action_value_token, next_state_value_token=next_state_value_token
            )
        )
        return jnp.sum(loss)

    target_gradient, successor_gradient = jax.grad(loss_of_tokens, argnums=(0, 1))(
        transition.target_action_value_token, transition.next_state_value_token
    )
    np.testing.assert_array_equal(np.asarray(target_gradient), 0.0)
    np.testing.assert_array_equal(np.asarray(successor_gradient), 0.0)

    graphdef, params = nnx.split(value_function, nnx.Param)

    def loss_of_params(params):
        loss, _ = nnx.merge(graphdef, params).compute_loss(transition)
        return jnp.sum(loss)

    gradients = jax.grad(loss_of_params)(params)
    for leaf in jax.tree.leaves(gradients["target_q_readout_head"]):
        np.testing.assert_array_equal(np.asarray(leaf), 0.0)
    for name in ("head", "v_head"):
        assert any(float(jnp.max(jnp.abs(leaf))) > 0 for leaf in jax.tree.leaves(gradients[name]))


def test_iql_readout_diagnostics_split_relabelled_goals_and_respect_the_loss_mask():
    value_function = _iql_readout_value_function()
    transition = _iql_readout_transition().replace(
        goal_relabelled=jnp.array([True, False, True, False]),
        value_loss_mask=jnp.array([True, True, False, True]),
    )
    _, info = value_function.compute_loss(transition)
    q_value = np.asarray(value_function.head(transition.action_value_token))
    np.testing.assert_allclose(float(info["relabelled_fraction"]), 1 / 3, rtol=1e-6)
    np.testing.assert_allclose(float(info["q_mean_relabelled"]), q_value[0], rtol=1e-5)
    np.testing.assert_allclose(float(info["q_mean_own_goal"]), q_value[[1, 3]].mean(), rtol=1e-5)
    np.testing.assert_allclose(float(info["q_mean"]), q_value[[0, 1, 3]].mean(), rtol=1e-5)


def test_iql_readout_target_head_starts_as_the_q_head_and_follows_it():
    value_function = _iql_readout_value_function()
    # Copies: the state's leaves follow the module when it is updated.
    initial_q_head = [np.array(leaf) for leaf in jax.tree.leaves(nnx.state(value_function.head))]
    for online, target in zip(
        initial_q_head, jax.tree.leaves(nnx.state(value_function.target_q_readout_head)), strict=True
    ):
        np.testing.assert_array_equal(online, np.asarray(target))
    nnx.update(value_function.head, jax.tree.map(lambda leaf: leaf + 1.0, nnx.state(value_function.head)))
    value_function.post_step_update()
    # target_decay is 0.75, so the target moves a quarter of the way.
    for before, after in zip(
        initial_q_head, jax.tree.leaves(nnx.state(value_function.target_q_readout_head)), strict=True
    ):
        np.testing.assert_allclose(np.asarray(after), before + 0.25, rtol=1e-6, atol=1e-6)


def test_iql_readout_needs_its_four_readouts_and_scalar_heads():
    value_function = _iql_readout_value_function()
    with pytest.raises(ValueError, match="successor V readouts"):
        value_function.compute_loss(_iql_readout_transition().replace(next_state_value_token=None))
    with pytest.raises(ValueError, match="scalar heads"):
        IQLReadoutValueFunctionConfig(
            network_config=PrecomputedFeaturesNetworkConfig(feature_dim=4, action_horizon=1),
            head_config=CategoricalHeadConfig(),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
