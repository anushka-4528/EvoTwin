"""Field-level encryption for sensitive health data at rest (NFR: Security).

Values are encrypted with Fernet (AES-128-CBC + HMAC-SHA256) and stored as
strings prefixed with ``enc:v1:``. The original type (str, list, number, dict)
is preserved by encrypting its JSON form. Values without the prefix are
returned unchanged, so data written before encryption was enabled can still
be read (run ``python -m app.scripts.encrypt_existing`` to migrate it).

Key: set FIELD_ENCRYPTION_KEY to a Fernet key
(``python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"``).
Without it, a key is derived from JWT_SECRET_KEY, which is acceptable for
local development only; production must set its own key and keep it out of
the database and source control. Losing the key makes encrypted data
unreadable.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from functools import lru_cache
from typing import Any

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

from app.core.config import get_settings

logger = logging.getLogger(__name__)

PREFIX = "enc:v1:"


class DecryptionError(RuntimeError):
    pass


def _development_key() -> str:
    settings = get_settings()
    digest = hashlib.sha256(f"evotwin-field-encryption:{settings.jwt_secret_key}".encode()).digest()
    return base64.urlsafe_b64encode(digest).decode()


@lru_cache
def _fernet() -> MultiFernet:
    """Encrypts with FIELD_ENCRYPTION_KEY; also decrypts data written with the development key.

    Data written before FIELD_ENCRYPTION_KEY was set used a key derived from
    JWT_SECRET_KEY. Keeping that key as a decrypt-only fallback means such data
    stays readable; ``python -m app.scripts.encrypt_existing`` re-encrypts it
    with the configured key. In production the fallback is not used.
    """
    settings = get_settings()
    key = settings.field_encryption_key.strip()
    if not key:
        if settings.environment.lower() == "production":
            raise RuntimeError("FIELD_ENCRYPTION_KEY must be set in production.")
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            logger.warning("FIELD_ENCRYPTION_KEY is not set; deriving a development key from JWT_SECRET_KEY.")
        return MultiFernet([Fernet(_development_key().encode())])
    keys = [Fernet(key.encode())]
    if settings.environment.lower() != "production":
        keys.append(Fernet(_development_key().encode()))
    return MultiFernet(keys)


def is_encrypted(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def encrypt_value(value: Any) -> Any:
    if value is None or is_encrypted(value):
        return value
    payload = json.dumps(value, default=str, ensure_ascii=False).encode("utf-8")
    return PREFIX + _fernet().encrypt(payload).decode("ascii")


def reencrypt_value(value: Any) -> Any:
    """Re-encrypt an encrypted value with the current primary key (key rotation)."""
    if not is_encrypted(value):
        return encrypt_value(value) if value is not None else value
    try:
        return PREFIX + _fernet().rotate(value[len(PREFIX):].encode("ascii")).decode("ascii")
    except InvalidToken as exc:
        raise DecryptionError("Stored data could not be decrypted with the configured key.") from exc


def decrypt_value(value: Any) -> Any:
    if not is_encrypted(value):
        return value
    try:
        return json.loads(_fernet().decrypt(value[len(PREFIX):].encode("ascii")))
    except InvalidToken as exc:
        raise DecryptionError("Stored data could not be decrypted with the configured key.") from exc
