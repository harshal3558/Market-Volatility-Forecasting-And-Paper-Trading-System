import pytest


@pytest.fixture(autouse=True)
def _clear_api_key_env_for_tests(monkeypatch):
    """Ensure tests start with open auth unless a test explicitly sets API_KEY."""
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("API_KEYS", "")
