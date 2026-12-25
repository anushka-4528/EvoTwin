"""Request rate limiting (FR8). Disabled under tests."""
import os

from slowapi import Limiter
from slowapi.util import get_remote_address

AUTH_LIMIT = os.getenv("AUTH_RATE_LIMIT", "10/minute")
DEFAULT_LIMIT = os.getenv("DEFAULT_RATE_LIMIT", "120/minute")

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[DEFAULT_LIMIT],
    enabled=not os.environ.get("PYTEST_CURRENT_TEST") and os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true",
)
