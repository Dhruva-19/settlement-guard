import pytest


@pytest.fixture(autouse=True)
def no_gemini_key(monkeypatch):
    """Tests must never use the real online AI."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)