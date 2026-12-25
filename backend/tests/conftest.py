import pytest

from app.core import crypto
from app.core.config import get_settings
from app.core.rate_limit import limiter

# Many tests register accounts from one client; rate limits would block them.
limiter.enabled = False


@pytest.fixture(autouse=True)
def offline_settings(monkeypatch):
    """Keep tests offline even when .env holds a real Gemini key and DEMO_MODE=false.

    Tests that need other values monkeypatch them again inside the test.
    """
    settings = get_settings()
    monkeypatch.setattr(settings, "demo_mode", True)
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "semantic_backend", "lexical")
    # Never use the real encryption key from .env in tests.
    monkeypatch.setattr(settings, "field_encryption_key", "")
    crypto._fernet.cache_clear()
    yield settings
    crypto._fernet.cache_clear()
