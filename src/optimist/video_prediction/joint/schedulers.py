"""Flow-matching schedulers of the joint video + action models.

`WanContinuousFlowMatchScheduler` is a JAX port of FastWAM's scheduler: shifted-uniform training timesteps with
a Gaussian-bump loss weight, and sigma-space Euler inference schedules. `Pi05ActionFlowTrainingScheduler` is
pi0.5's action-flow training distribution (Beta(1.5, 1) time, unweighted loss), expressed in the same timestep
units. `UnweightedFlowMatchScheduler` is the shifted-uniform schedule with LTX-2's unit loss weight, and
`flow_euler_sigmas` is LTX-2's Euler generation schedule.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from optimist_core import array_typing as at


def _phi(u: Any, shift: float) -> Any:
    """sigma = shift*u / (1 + (shift-1)*u). Maps [0, 1] -> [0, 1]. Works for both numpy and jax arrays."""
    return shift * u / (1.0 + (shift - 1.0) * u)


def flow_euler_sigmas(
    num_inference_steps: int, shift: float, shift_terminal: float | None
) -> at.Float[np.ndarray, " sigmas"]:
    """LTX-2's Euler sampling sigmas: `num_inference_steps` descending sigmas followed by the terminal 0.

    Uniform sigmas from 1 to `1 / num_inference_steps` are shifted by `shift`; with `shift_terminal` they are then
    stretched so the last one before the terminal 0 equals it (diffusers' `FlowMatchEulerDiscreteScheduler` with
    dynamic shifting and `shift_terminal`). A single step goes from sigma 1 straight to 0, with nothing to stretch.
    """
    sigmas = _phi(np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps), shift)
    if shift_terminal is not None and num_inference_steps > 1:
        one_minus_sigmas = 1.0 - sigmas
        sigmas = 1.0 - one_minus_sigmas * (1.0 - shift_terminal) / one_minus_sigmas[-1]
    return np.append(sigmas, 0.0).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class WanContinuousFlowMatchScheduler:
    """Port of `fastwam.models.wan22.schedulers.scheduler_continuous.WanContinuousFlowMatchScheduler`.

    Semantics match the torch reference bit-for-bit (parity-tested in
    `joint/model_test.py`). Precomputed loss-weight normalisation constants are stored as
    plain Python floats so the dataclass stays hash-friendly.
    """

    shift: float = 5.0
    num_train_timesteps: int = 1000
    eps: float = 1e-10

    # Populated by __post_init__ (precomputed on the host at init time).
    y_min: float = dataclasses.field(init=False)
    weight_norm_const: float = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if self.num_train_timesteps <= 0:
            raise ValueError(f"num_train_timesteps must be positive, got {self.num_train_timesteps}")
        if self.shift <= 0:
            raise ValueError(f"shift must be positive, got {self.shift}")
        steps = self.num_train_timesteps
        # linspace(1, 0, steps+1)[:-1] in float64, matching the torch reference exactly.
        u_grid = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)[:-1]
        t_grid = _phi(u_grid, self.shift) * float(steps)
        y_grid = np.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
        y_min = float(y_grid.min())
        norm_const = float((y_grid - y_min).mean())
        object.__setattr__(self, "y_min", y_min)
        object.__setattr__(self, "weight_norm_const", norm_const)

    def sample_training_t(self, rng: at.KeyArrayLike, batch_size: int) -> jnp.ndarray:
        """Uniform u → φ(u, shift) → scaled to [0, num_train_timesteps]."""
        u = jax.random.uniform(rng, (batch_size,), dtype=jnp.float32)
        sigma = _phi(u, self.shift)
        return sigma * float(self.num_train_timesteps)

    def add_noise(self, x0: jnp.ndarray, noise: jnp.ndarray, timestep: jnp.ndarray) -> jnp.ndarray:
        """x_t = (1 - sigma)*x0 + sigma*noise, sigma = timestep / num_train_timesteps broadcast over non-batch dims.

        Sigma and the mix stay float32 and only the result is cast to `x0.dtype`: a bfloat16 sigma
        would be off by up to 2^-9, about two timestep units at 1000 train timesteps.
        """
        sigma = (timestep / float(self.num_train_timesteps)).astype(jnp.float32)
        sigma = sigma.reshape(sigma.shape + (1,) * (x0.ndim - 1))
        return ((1.0 - sigma) * x0 + sigma * noise).astype(x0.dtype)

    @staticmethod
    def training_target(x0: jnp.ndarray, noise: jnp.ndarray, timestep: jnp.ndarray) -> jnp.ndarray:
        """Target = noise - x0 (timestep arg kept for API parity; unused)."""
        del timestep
        return noise - x0

    def training_weight(self, timestep: jnp.ndarray) -> jnp.ndarray:
        """Gaussian bump centred at mid-timestep, shifted + normalised."""
        t = timestep.astype(jnp.float32)
        steps = float(self.num_train_timesteps)
        y = jnp.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        y_shifted = y - self.y_min
        return y_shifted / (self.weight_norm_const + self.eps)

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        dtype: jnp.dtype = jnp.float32,
        shift_override: float | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return (timesteps, deltas) for sigma-space Euler (non-uniform delta-sigma)."""
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        shift = self.shift if shift_override is None else float(shift_override)
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        u_steps = jnp.linspace(1.0, 0.0, num_inference_steps + 1, dtype=jnp.float32)
        sigma_steps = _phi(u_steps, shift)
        timesteps = sigma_steps[:-1] * float(self.num_train_timesteps)
        deltas = sigma_steps[1:] - sigma_steps[:-1]
        return timesteps.astype(dtype), deltas.astype(dtype)

    @staticmethod
    def step(model_output: jnp.ndarray, delta: jnp.ndarray, sample: jnp.ndarray) -> jnp.ndarray:
        """Explicit Euler in sigma-space: x_{sigma+dsigma} = x_sigma + velocity*dsigma."""
        delta = delta.astype(sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.reshape(delta.shape + (1,) * (sample.ndim - 1))
        return sample + model_output * delta


@dataclasses.dataclass(frozen=True)
class UnweightedFlowMatchScheduler(WanContinuousFlowMatchScheduler):
    """Shifted-uniform training timesteps with an unweighted loss (LTX-2's recipe)."""

    def training_weight(self, timestep: jnp.ndarray) -> jnp.ndarray:
        return jnp.ones_like(timestep, dtype=jnp.float32)


@dataclasses.dataclass(frozen=True)
class Pi05ActionFlowTrainingScheduler:
    """pi0.5's action-flow training distribution, expressed in timestep units `[0, num_train_timesteps]`.

    Same training-side interface as `WanContinuousFlowMatchScheduler` (the model calls
    `sample_training_t` / `add_noise` / `training_target` / `training_weight` on either), with
    pi0's timestep distribution instead of the shifted-uniform one. Inference uses a `WanContinuousFlowMatchScheduler` (`build_inference_schedule`).
    """

    num_train_timesteps: int = 1000

    def __post_init__(self) -> None:
        if self.num_train_timesteps <= 0:
            raise ValueError(f"num_train_timesteps must be positive, got {self.num_train_timesteps}")

    def sample_training_t(self, rng: at.KeyArrayLike, batch_size: int) -> jnp.ndarray:
        """Beta(1.5, 1) time rescaled to [0.001, 1] (as in `Pi0.compute_loss`), then to timestep units."""
        normalized_time = jax.random.beta(rng, 1.5, 1.0, (batch_size,), dtype=jnp.float32) * 0.999 + 0.001
        return normalized_time * float(self.num_train_timesteps)

    def add_noise(self, x0: jnp.ndarray, noise: jnp.ndarray, timestep: jnp.ndarray) -> jnp.ndarray:
        """x_t = (1 - t)*x0 + t*noise with t = timestep / num_train_timesteps broadcast over non-batch dims.

        Mixed in float32 and rounded once to `x0.dtype`, as in `WanContinuousFlowMatchScheduler.add_noise`.
        """
        normalized_time = (timestep / float(self.num_train_timesteps)).astype(jnp.float32)
        normalized_time = normalized_time.reshape(normalized_time.shape + (1,) * (x0.ndim - 1))
        return ((1.0 - normalized_time) * x0 + normalized_time * noise).astype(x0.dtype)

    @staticmethod
    def training_target(x0: jnp.ndarray, noise: jnp.ndarray, timestep: jnp.ndarray) -> jnp.ndarray:
        """Target = noise - x0 (timestep arg kept for API parity; unused)."""
        del timestep
        return noise - x0

    @staticmethod
    def training_weight(timestep: jnp.ndarray) -> jnp.ndarray:
        """Unit weight at every timestep: pi0.5 trains an unweighted flow MSE."""
        return jnp.ones_like(timestep)
