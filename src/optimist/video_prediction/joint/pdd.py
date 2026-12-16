"""Parallel Decoding Distillation (PDD) of a joint video model into a few-step, guidance-free student.

PDD (Shaul et al., arXiv 2607.26004; reference implementation in NVIDIA FastGen) distills a flow model's guided
sampler into a student that crosses several intervals of a fine time grid per forward pass. The grid has
`num_intervals` intervals between noise (sigma 1) and data (sigma 0). The student shares the teacher's trunk and
replaces its output projection with one projection per interval ("head"): from a state at the start of a block, head
`k` predicts the mean velocity over interval `k`. A block of intervals is crossed in one forward pass by summing the
heads' velocities weighted by the intervals' sigma steps, which equals one projection with the weighted sum of the
heads' kernels and biases.

Training is data-free: the student rolls its own trajectory from noise to a block start, then one head `k` in the
block is regressed onto the teacher's guided Euler velocity at the state the student's own heads reach at the start of
interval `k`. Velocities follow the sampler's convention `dx/dsigma = noise - data`, so a step from sigma `a` to `b`
is `x + (b - a) * v`.
"""

import dataclasses
from typing import Any

from flax import nnx
import jax.numpy as jnp
import numpy as np

from optimist_core import array_typing as at


@dataclasses.dataclass(frozen=True)
class PddConfig:
    """PDD distillation settings for a `JointVideoModelConfig`.

    With `distill=True` the model is a student under distillation. `teacher_params_path` is the
    `.../<step>/params` item of the teacher's joint checkpoint; its `critic/params/backbone` initializes the student
    and is the frozen teacher. `negative_text_embeddings_path` is the guidance negative prompt (an `.npy` with its
    mask beside it as `.mask.npy`, like `uncond_text_embeddings_path`). The teacher target is the guided velocity as
    served: `teacher_guidance_scale` with `teacher_guidance_rescale`.

    With `distill=False` the model carries the heads of a student that is already distilled (a checkpoint of it holds
    the trunk and the heads) and trains through its ordinary loss, e.g. MoT experts on the frozen trunk with the heads
    frozen too. There is no teacher, so both paths must be unset; `grid_shift`, `num_intervals` and the block sizes
    are those the heads were distilled with, since they decide how the heads are sampled.

    Block starts lie on multiples of `min_block_intervals`; the supervised head lies up to `max_block_intervals - 1`
    intervals past the start, so the student serves every block size from `min_block_intervals` to
    `max_block_intervals` (NFE `num_intervals / max_block_intervals` to `num_intervals / min_block_intervals`).
    """

    teacher_params_path: str | None = None
    negative_text_embeddings_path: str | None = None
    grid_shift: float = dataclasses.field(kw_only=True)
    distill: bool = True
    num_intervals: int = 256
    min_block_intervals: int = 32
    max_block_intervals: int = 64
    teacher_guidance_scale: float = 3.0
    teacher_guidance_rescale: float = 0.7

    def __post_init__(self) -> None:
        has_teacher_paths = (self.teacher_params_path is not None, self.negative_text_embeddings_path is not None)
        if self.distill and not all(has_teacher_paths):
            raise ValueError(
                "A PDD student under distillation needs teacher_params_path and negative_text_embeddings_path."
            )
        if not self.distill and any(has_teacher_paths):
            raise ValueError(
                "A PDD model that does not distill has no teacher: leave teacher_params_path and "
                "negative_text_embeddings_path unset."
            )
        if self.num_intervals % self.min_block_intervals:
            raise ValueError(
                f"num_intervals={self.num_intervals} must be a multiple of min_block_intervals="
                f"{self.min_block_intervals}."
            )
        if not self.min_block_intervals <= self.max_block_intervals <= self.num_intervals:
            raise ValueError(
                f"Need min_block_intervals <= max_block_intervals <= num_intervals, got {self.min_block_intervals}, "
                f"{self.max_block_intervals}, {self.num_intervals}."
            )
        if self.grid_shift <= 0:
            raise ValueError(f"grid_shift must be positive, got {self.grid_shift}.")
        if self.teacher_guidance_scale <= 0:
            raise ValueError("The teacher target needs a positive teacher_guidance_scale.")

    @property
    def num_phases(self) -> int:
        """Block starts per trajectory: training cycles through them, one per optimizer step."""
        return self.num_intervals // self.min_block_intervals

    def sigma_grid(self) -> at.Float[np.ndarray, " num_nodes"]:
        return sigma_grid(self.num_intervals, self.grid_shift)

    def block_nodes(self, num_function_evaluations: int) -> list[int]:
        """Grid indices of the block boundaries of a `num_function_evaluations`-pass sampler (balanced blocks)."""
        if self.num_intervals % num_function_evaluations:
            raise ValueError(
                f"num_intervals={self.num_intervals} is not divisible into {num_function_evaluations} blocks."
            )
        block = self.num_intervals // num_function_evaluations
        if not self.min_block_intervals <= block <= self.max_block_intervals or block % self.min_block_intervals:
            raise ValueError(
                f"{num_function_evaluations} passes need blocks of {block} intervals; trained blocks are multiples of "
                f"{self.min_block_intervals} up to {self.max_block_intervals}."
            )
        return [index * block for index in range(num_function_evaluations + 1)]


def distills(pdd: PddConfig | None) -> bool:
    """Whether a model with PDD settings `pdd` is a student under distillation, which trains through
    `JointVideoModel.compute_pdd_loss` against a frozen teacher; a model without them, or one that only carries
    distilled heads, trains through its ordinary loss."""
    return pdd is not None and pdd.distill


def sigma_grid(num_intervals: int, shift: float) -> at.Float[np.ndarray, " num_nodes"]:
    """Descending sigmas of the PDD grid: uniform times from 1 to 0 shifted by `shift` (`s*u / (1 + (s-1)*u)`, the
    flow-shift of the sampler's schedules), computed in float64 and ending at exactly 0."""
    uniform = np.linspace(1.0, 0.0, num_intervals + 1, dtype=np.float64)
    sigmas = shift * uniform / (1.0 + (shift - 1.0) * uniform)
    sigmas[0], sigmas[-1] = 1.0, 0.0
    return sigmas


def interval_steps(sigmas: at.Float[np.ndarray, " num_nodes"]) -> at.Float[np.ndarray, " num_intervals"]:
    """Each interval's (negative) sigma step `sigma_{j+1} - sigma_j`."""
    return np.diff(sigmas)


class PddHeads(nnx.Module):
    """One output projection per grid interval, `kernel [num_intervals, inner_dim, channels]` and `bias
    [num_intervals, channels]`, applied to the trunk's video tokens after its final norm and modulation.

    Initialized to zeros here; the weight loader copies the teacher's output projection into every head.
    """

    def __init__(self, num_intervals: int, inner_dim: int, out_channels: int, *, param_dtype: Any) -> None:
        self.kernel = nnx.Param(jnp.zeros((num_intervals, inner_dim, out_channels), dtype=param_dtype))
        self.bias = nnx.Param(jnp.zeros((num_intervals, out_channels), dtype=param_dtype))

    def weighted(
        self,
        hidden: at.Float[at.Array, "b tokens inner_dim"],
        interval_weights: at.Float[at.Array, "b num_intervals"],
    ) -> at.Float[at.Array, "b tokens channels"]:
        """`sum_j interval_weights[:, j] * (hidden @ kernel[j] + bias[j])`, through one fused projection per row."""
        weights = interval_weights.astype(jnp.float32)
        fused_kernel = jnp.einsum("bn,nic->bic", weights, self.kernel.value.astype(jnp.float32))
        fused_bias = jnp.einsum("bn,nc->bc", weights, self.bias.value.astype(jnp.float32))
        projected = jnp.einsum(
            "bti,bic->btc", hidden, fused_kernel.astype(hidden.dtype), preferred_element_type=jnp.float32
        )
        return projected + fused_bias[:, None, :]

    def single(
        self,
        hidden: at.Float[at.Array, "b tokens inner_dim"],
        head_index: at.Int[at.Array, " b"],
    ) -> at.Float[at.Array, "b tokens channels"]:
        """Row `b`'s head `head_index[b]` applied to its tokens."""
        kernel = self.kernel.value[head_index].astype(hidden.dtype)
        bias = self.bias.value[head_index].astype(jnp.float32)
        return jnp.einsum("bti,bic->btc", hidden, kernel, preferred_element_type=jnp.float32) + bias[:, None, :]


def block_weights(
    interval_step: at.Float[at.Array, " num_intervals"],
    start: at.Int[at.Array, "*b"],
    end: at.Int[at.Array, "*b"],
) -> at.Float[at.Array, "*b num_intervals"]:
    """Sigma-step weights of the intervals in `[start, end)`, zero elsewhere (all zero for an empty block)."""
    index = jnp.arange(interval_step.shape[0])
    inside = (index >= jnp.asarray(start)[..., None]) & (index < jnp.asarray(end)[..., None])
    return jnp.where(inside, interval_step, 0.0)


def tokens_to_latents(
    tokens: at.Float[at.Array, "b tokens channels"], latent_shape: tuple[int, ...]
) -> at.Float[at.Array, "b channels frames height width"]:
    """Unpatchify unit-patch video tokens (frame-major, then height, then width) into `[b, c, t, h, w]` latents."""
    batch_size, channels, num_frames, height, width = latent_shape
    if tokens.shape != (batch_size, num_frames * height * width, channels):
        raise ValueError(f"Tokens {tokens.shape} do not unpatchify into latents {latent_shape} at unit patch size.")
    return jnp.transpose(tokens.reshape(batch_size, num_frames, height, width, channels), (0, 4, 1, 2, 3))


def tiled_heads_from_projection(
    kernel: at.Float[np.ndarray, "inner_dim channels"], bias: at.Float[np.ndarray, " channels"], num_intervals: int
) -> dict[str, np.ndarray]:
    """`PddHeads` parameters with every head a copy of the output projection `(kernel, bias)`."""
    kernel = np.asarray(kernel)
    bias = np.asarray(bias)
    return {
        "kernel": np.broadcast_to(kernel[None], (num_intervals, *kernel.shape)).copy(),
        "bias": np.broadcast_to(bias[None], (num_intervals, *bias.shape)).copy(),
    }
