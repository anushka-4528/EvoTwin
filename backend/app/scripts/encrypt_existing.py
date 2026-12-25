"""Encrypt sensitive fields at rest, and re-encrypt data written with an older key.

Usage (from backend/):  python -m app.scripts.encrypt_existing
* Plaintext sensitive fields are encrypted with FIELD_ENCRYPTION_KEY.
* Values encrypted with the development key (derived from JWT_SECRET_KEY,
  used before FIELD_ENCRYPTION_KEY was set) are re-encrypted with it.
Safe to re-run. Back up the database first: python -m app.scripts.backup_db
"""
import asyncio

from app.core.config import get_settings
from app.core.crypto import encrypt_value, is_encrypted, reencrypt_value
from app.database.connection import get_raw_db
from app.database.encryption import ENCRYPTED_FIELDS


async def main() -> None:
    if not get_settings().field_encryption_key.strip():
        raise SystemExit("Set FIELD_ENCRYPTION_KEY in .env first (see README, Security and privacy).")
    db = get_raw_db()
    for name, fields in ENCRYPTED_FIELDS.items():
        encrypted = rotated = 0
        async for document in db[name].find({}):
            changes = {}
            for key in fields:
                value = document.get(key)
                if value is None:
                    continue
                if is_encrypted(value):
                    new_value = reencrypt_value(value)
                    if new_value != value:
                        changes[key] = new_value
                        rotated += 1
                else:
                    changes[key] = encrypt_value(value)
                    encrypted += 1
            if changes:
                await db[name].update_one({"_id": document["_id"]}, {"$set": changes})
        print(f"{name}: encrypted {encrypted} field(s), re-encrypted {rotated} field(s)")


if __name__ == "__main__":
    asyncio.run(main())
