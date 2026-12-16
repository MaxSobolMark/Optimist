"""Context-local resolution of LeRobot source assets.

Ordinary dataset reads use their configured source paths. Storage adapters may
temporarily provide local payloads for one sample without coupling the LeRobot
loader to the adapter's storage layout.
"""

from collections.abc import Iterator
from contextlib import contextmanager
import contextvars
from typing import Protocol


class LeRobotAssetProvider(Protocol):
    """Resolve source assets for the sample currently being assembled."""

    def resolve_path(self, source_path: str) -> str: ...


_ACTIVE_PROVIDER: contextvars.ContextVar[LeRobotAssetProvider | None] = contextvars.ContextVar(
    "lerobot_asset_provider",
    default=None,
)


@contextmanager
def activate(provider: LeRobotAssetProvider) -> Iterator[None]:
    """Use ``provider`` for all LeRobot asset reads in this context."""
    token = _ACTIVE_PROVIDER.set(provider)
    try:
        yield
    finally:
        _ACTIVE_PROVIDER.reset(token)


def active_provider() -> LeRobotAssetProvider | None:
    """Return the provider active in the current context, if any."""
    return _ACTIVE_PROVIDER.get()


def resolve_path(source_path: str) -> str:
    """Resolve a source path, or return it unchanged outside a provider context."""
    provider = active_provider()
    return source_path if provider is None else provider.resolve_path(source_path)
