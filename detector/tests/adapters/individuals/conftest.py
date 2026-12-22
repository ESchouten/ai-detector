import pytest

from aidetector.adapters.individuals import galleries, register


@pytest.fixture(autouse=True)
def without_waiting(monkeypatch):
    """Look at names.json and make galleries whenever they are asked for."""
    monkeypatch.setattr(register, "LOOKING", 0)
    monkeypatch.setattr(galleries, "RESTING", 1)
