import pytest

from src.shared import config


def _toolbox_up() -> bool:
    import urllib.request

    try:
        urllib.request.urlopen(config.TOOLBOX_URL, timeout=1)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _toolbox_up(), reason="Toolbox server not running")
def test_load_toolset_and_call():
    from toolbox_core import ToolboxSyncClient

    client = ToolboxSyncClient(config.TOOLBOX_URL)
    tools = client.load_toolset("northwind")
    names = {t.__name__ for t in tools}
    assert "search-products" in names or "search_products" in names
    client.close()
