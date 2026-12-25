import asyncio

from app.core.crypto import decrypt_value, encrypt_value, is_encrypted
from app.database.connection import InMemoryAsyncDatabase, InMemoryDatabase
from app.database.encryption import EncryptedDatabase


def _dbs():
    raw = InMemoryDatabase("test", InMemoryAsyncDatabase()._store)
    return raw, EncryptedDatabase(raw)


def test_values_round_trip_with_type():
    for value in ["Asthma", ["Peanuts", "Shellfish"], 118, {"a": 1}]:
        token = encrypt_value(value)
        assert is_encrypted(token) and token != value
        assert decrypt_value(token) == value
    assert encrypt_value(None) is None
    assert decrypt_value("plain text") == "plain text"


def test_sensitive_fields_are_encrypted_at_rest_and_readable_through_app():
    raw, db = _dbs()

    async def scenario():
        await db.users.insert_one({"_id": "u1", "email": "a@example.com", "allergies": ["Peanuts"], "age": 30})
        stored = await raw.users.find_one({"_id": "u1"})
        assert is_encrypted(stored["allergies"]) and stored["age"] == 30 and stored["email"] == "a@example.com"
        assert (await db.users.find_one({"_id": "u1"}))["allergies"] == ["Peanuts"]

        await db.users.update_one({"_id": "u1"}, {"$set": {"medications_details": "Inhaler"}})
        assert is_encrypted((await raw.users.find_one({"_id": "u1"}))["medications_details"])

        # Equality on an encrypted field still works (filtered after decryption).
        await db.memories.insert_one({"user_id": "u1", "category": "goal", "content": "Sleep better", "active": True})
        await db.memories.insert_one({"user_id": "u1", "category": "goal", "content": "Run 5k", "active": True})
        found = await db.memories.find_one({"user_id": "u1", "content": "Run 5k"})
        assert found and found["content"] == "Run 5k"
        assert await db.memories.count_documents({"user_id": "u1", "content": "Sleep better"}) == 1
        await db.memories.update_one({"user_id": "u1", "content": "Run 5k"}, {"$set": {"active": False}})
        assert [m["content"] async for m in db.memories.find({"user_id": "u1", "active": True})] == ["Sleep better"]
        raw_contents = [m["content"] async for m in raw.memories.find({"user_id": "u1"})]
        assert all(is_encrypted(content) for content in raw_contents)

    asyncio.run(scenario())


def test_key_rotation_keeps_old_data_readable(monkeypatch):
    from cryptography.fernet import Fernet

    from app.core import crypto
    from app.core.config import get_settings

    crypto._fernet.cache_clear()
    old_token = encrypt_value(["Peanuts"])  # written with the development key
    monkeypatch.setattr(get_settings(), "field_encryption_key", Fernet.generate_key().decode())
    crypto._fernet.cache_clear()
    try:
        assert decrypt_value(old_token) == ["Peanuts"]  # still readable after setting a key
        rotated = crypto.reencrypt_value(old_token)
        assert rotated != old_token and decrypt_value(rotated) == ["Peanuts"]
        # The rotated value no longer depends on the development key.
        primary_only = crypto.MultiFernet([Fernet(get_settings().field_encryption_key.encode())])
        primary_only.decrypt(rotated[len(crypto.PREFIX):].encode())
    finally:
        monkeypatch.undo()
        crypto._fernet.cache_clear()
