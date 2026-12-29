import asyncio
import os
import uuid

import pytest

from app.core.config import get_settings
from app.database import connection


def test_real_mongodb_connection_and_crud(monkeypatch):
    """Opt-in integration test against the disposable MongoDB service in CI."""
    if os.environ.get("EVOTWIN_USE_REAL_MONGO_TESTS") != "1":
        pytest.skip("Set EVOTWIN_USE_REAL_MONGO_TESTS=1 to use a real MongoDB instance.")

    settings = get_settings()
    assert settings.mongo_db_name == "evotwin_ci_integration", "Refusing to run against a non-CI database."

    # Ensure this test uses a fresh Motor client, not a client cached by another test.
    old_client = connection._default_client
    connection._default_client = None
    client = connection.get_database_client()
    collection = client[settings.mongo_db_name]["integration_probe"]
    marker = f"evotwin-{uuid.uuid4().hex}"

    async def exercise():
        await client.admin.command("ping")
        try:
            inserted = await collection.insert_one({"marker": marker, "value": "persisted"})
            found = await collection.find_one({"_id": inserted.inserted_id})
            assert found is not None
            assert found["marker"] == marker
            assert found["value"] == "persisted"

            updated = await collection.update_one({"marker": marker}, {"$set": {"value": "updated"}})
            assert updated.modified_count == 1
            found_again = await collection.find_one({"marker": marker})
            assert found_again["value"] == "updated"
        finally:
            await collection.delete_many({"marker": marker})

    try:
        asyncio.run(exercise())
    finally:
        client.close()
        connection._default_client = old_client
