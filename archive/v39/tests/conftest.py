from pathlib import Path

import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        folder = Path(item.path).parent.name
        if folder in {"unit", "integration", "regression", "performance"}:
            item.add_marker(getattr(pytest.mark, folder))
