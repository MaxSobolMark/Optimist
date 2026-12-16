from optimist_data import lerobot_asset_provider


class _Provider:
    def __init__(self, name: str) -> None:
        self._name = name

    def resolve_path(self, source_path: str) -> str:
        return f"{self._name}:{source_path}"


def test_no_provider_uses_source_assets():
    assert lerobot_asset_provider.resolve_path("source") == "source"


def test_nested_provider_activation_restores_outer_provider():
    outer = _Provider("outer")
    inner = _Provider("inner")

    with lerobot_asset_provider.activate(outer):
        assert lerobot_asset_provider.resolve_path("source") == "outer:source"
        with lerobot_asset_provider.activate(inner):
            assert lerobot_asset_provider.resolve_path("source") == "inner:source"
        assert lerobot_asset_provider.resolve_path("source") == "outer:source"

    assert lerobot_asset_provider.active_provider() is None
