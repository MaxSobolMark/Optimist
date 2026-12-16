import dataclasses
from typing import Protocol, runtime_checkable

import optax


@runtime_checkable
class LRScheduleConfig(Protocol):
    def create(self) -> optax.Schedule: ...


@dataclasses.dataclass(frozen=True)
class ConstantSchedule(LRScheduleConfig):
    """Constant learning rate schedule (no warmup or decay)."""

    lr: float = 3e-4

    def create(self) -> optax.Schedule:
        return optax.constant_schedule(self.lr)


@dataclasses.dataclass(frozen=True)
class CosineDecaySchedule(LRScheduleConfig):
    """Cosine decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 2.5e-5
    decay_steps: int = 30_000
    decay_lr: float = 2.5e-6

    def create(self) -> optax.Schedule:
        return optax.warmup_cosine_decay_schedule(
            init_value=self.peak_lr / (self.warmup_steps + 1),
            peak_value=self.peak_lr,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            end_value=self.decay_lr,
        )


@runtime_checkable
class OptimizerConfig(Protocol):
    def create(self, lr: optax.ScalarOrSchedule) -> optax.GradientTransformation: ...


@dataclasses.dataclass(frozen=True)
class AdamW(OptimizerConfig):
    """AdamW optimizer."""

    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 1e-10
    # None removes the clip stage entirely: computing the global norm reads the full summed
    # gradient on every device, which blocks XLA's all-reduce -> reduce-scatter rewrite under FSDP.
    clip_gradient_norm: float | None = 1.0

    def create(self, lr: optax.ScalarOrSchedule) -> optax.GradientTransformation:
        tx = optax.adamw(
            lr,
            b1=self.b1,
            b2=self.b2,
            eps=self.eps,
            weight_decay=self.weight_decay,
        )
        if self.clip_gradient_norm is not None:
            tx = optax.chain(optax.clip_by_global_norm(self.clip_gradient_norm), tx)
        return tx
