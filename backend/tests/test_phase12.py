import asyncio
from datetime import datetime, timedelta
import threading
from types import SimpleNamespace

import pytest

from app.services.gemini_service import (
    GeminiConfigurationError,
    GeminiUnavailableError,
    generate_gemini_response,
    validate_gemini_response,
)
from app.services.rpe import build_rpe_prompt, get_rpe_system_instructions
from app.services.context_builder import (
    discover_context,
    rank_context,
    structure_context,
    validate_context,
)
from app.services.vector_service import VectorMemoryService
from app.services.atee import classify_feedback
from app.database.connection import InMemoryAsyncDatabase
from app.services.memory_service import reconcile_vector_index, run_vector_operation, sync_vector_index_entry


def test_validate_gemini_response_success():
    payload = validate_gemini_response(
        '{"response_text":"Use a short walk.","personalized_observations":[],"recommendations":["Walk gently"],'
        '"rationale":"Educational guidance.","evidence_sources":[],"uncertainty":"Individual needs vary.",'
        '"safety_notice":"Not medical advice.","follow_up_question":null}'
    )
    assert payload["response_text"] == "Use a short walk."


def test_validate_gemini_empty_and_invalid():
    with pytest.raises(GeminiUnavailableError):
        validate_gemini_response("")
    with pytest.raises(GeminiUnavailableError):
        validate_gemini_response("not json")
    with pytest.raises(GeminiUnavailableError):
        validate_gemini_response("null")


def test_generate_gemini_missing_key(monkeypatch):
    from app.core import config

    # Blank the key on the settings object: .env may hold a real key, which
    # would otherwise turn this into a live API call.
    monkeypatch.setattr(config.get_settings(), "gemini_api_key", "")
    with pytest.raises(GeminiConfigurationError):
        asyncio.run(generate_gemini_response("system", "query"))


def test_generate_gemini_retries_transient_failure(monkeypatch):
    from google import genai

    calls = []

    class TemporaryServiceError(Exception):
        status_code = 503

    class FakeModels:
        async def generate_content(self, *, model, contents, config):
            calls.append(model)
            if len(calls) == 1:
                raise TemporaryServiceError()
            return SimpleNamespace(text=(
                '{"response_text":"A personalized reply.","personalized_observations":[],"recommendations":[],'
                '"rationale":"Uses supplied context.","evidence_sources":[],"uncertainty":"Needs may vary.",'
                '"safety_notice":"Educational guidance.","follow_up_question":null}'
            ))

    class FakeClient:
        def __init__(self, *, api_key):
            assert api_key == "test-key"
            self.aio = SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(
        "app.services.gemini_service.get_settings",
        lambda: SimpleNamespace(
            gemini_api_key="test-key",
            gemini_model="gemini-2.0-flash",
            gemini_timeout_seconds=5,
        ),
    )
    monkeypatch.setattr(genai, "Client", FakeClient)
    response = asyncio.run(generate_gemini_response("system", "query"))

    assert response["response_text"] == "A personalized reply."
    assert calls == ["gemini-2.0-flash", "gemini-2.0-flash"]


def test_generate_gemini_tries_supported_model_when_configured_model_missing(monkeypatch):
    from google import genai

    calls = []

    class ModelNotFoundError(Exception):
        status_code = 404

    class FakeModels:
        async def generate_content(self, *, model, contents, config):
            calls.append(model)
            if model == "missing-model":
                raise ModelNotFoundError("model not found")
            return SimpleNamespace(text=(
                '{"response_text":"A personalized reply.","personalized_observations":[],"recommendations":[],'
                '"rationale":"Uses supplied context.","evidence_sources":[],"uncertainty":"Needs may vary.",'
                '"safety_notice":"Educational guidance.","follow_up_question":null}'
            ))

    class FakeClient:
        def __init__(self, *, api_key):
            self.aio = SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(
        "app.services.gemini_service.get_settings",
        lambda: SimpleNamespace(
            gemini_api_key="test-key",
            gemini_model="missing-model",
            gemini_timeout_seconds=5,
        ),
    )
    monkeypatch.setattr(genai, "Client", FakeClient)
    response = asyncio.run(generate_gemini_response("system", "query"))

    assert response["response_text"] == "A personalized reply."
    assert calls == ["missing-model", "gemini-2.5-flash"]


def test_rpe_prompt_separates_context_and_query():
    prompt = build_rpe_prompt(
        "Suggest a workout",
        [{"label": "Preferred activities", "value": "Cycling", "source": "profile"}],
    )
    instructions = get_rpe_system_instructions()
    assert "SYSTEM" not in instructions
    assert "Cycling" in prompt
    assert "Suggest a workout" in prompt
    assert "Do not diagnose conditions" in instructions


def test_accm_four_stage_ranking_and_deduplication():
    user = {
        "preferred_activities": ["Cycling"],
        "avoided_activities": ["Running"],
        "goals": ["Improve fitness"],
    }
    memories = [
        {"id": "1", "category": "preferred_activity", "content": "Cycling",
         "memory_type": "long_term", "confidence": 0.9, "importance": 0.8,
         "created_at": datetime.utcnow()},
        {"id": "2", "category": "preferred_activity", "content": "Cycling",
         "memory_type": "long_term", "confidence": 0.9, "importance": 0.8,
         "created_at": datetime.utcnow()},
    ]
    candidates = discover_context(
        "Suggest a workout for tomorrow",
        user,
        None,
        memories,
        [],
        [],
        [{"category": "preferred_activity", "content": "Cycling", "memory_type": "long_term",
          "confidence": 0.9, "importance": 0.8, "semantic_similarity": 0.95}],
    )
    validated = validate_context(candidates, "Suggest a workout for tomorrow")
    ranked = rank_context(validated, "Suggest a workout for tomorrow")
    structured = structure_context(ranked)
    assert any("Cycling" in item["value"] for item in structured)
    assert len({(item["label"], item["value"]) for item in structured}) == len(structured)
    assert all(0 <= item["relevance"] <= 1 for item in ranked)


def test_atee_separates_temporary_persistent_and_general_feedback():
    temporary = classify_feedback("I have a headache today.")
    assert temporary["classification"] == "temporary_circumstance"
    assert temporary["memory_type"] == "session"

    persistent = classify_feedback("I no longer eat dairy.")
    assert persistent["classification"] == "persistent_lifestyle_change"
    assert persistent["pending_change"]["requires_confirmation"] is True
    assert persistent["pending_change"]["value"] == "Avoid dairy"

    correction = classify_feedback("I don't have that allergy anymore.")
    assert correction["clarification_required"]
    assert correction["pending_change"] is None

    contradiction = classify_feedback("I prefer running, but I avoid running.")
    assert contradiction["classification"] == "contradiction"
    assert contradiction["clarification_required"]

    general = classify_feedback("That recommendation was irrelevant.")
    assert general["classification"] == "general_feedback"
    assert general["memory_type"] is None
    assert general["activity_changes"] == []


class FakeChromaCollection:
    def __init__(self):
        self.records = {}

    def upsert(self, ids, documents, metadatas, embeddings=None):
        for memory_id, document, metadata in zip(ids, documents, metadatas):
            self.records[memory_id] = {"document": document, "metadata": metadata}

    def delete(self, ids):
        for memory_id in ids:
            self.records.pop(memory_id, None)

    def get(self, where=None, include=None):
        ids = list(self.records)
        metadatas = [dict(self.records[item]["metadata"]) for item in ids]
        return {"ids": ids, "metadatas": metadatas}

    def update(self, ids, metadatas):
        for memory_id, metadata in zip(ids, metadatas):
            self.records[memory_id]["metadata"] = metadata

    def query(self, query_embeddings, n_results, where, include):
        user_id = where["user_id"]
        ids = []
        documents = []
        metadatas = []
        distances = []
        for memory_id, record in self.records.items():
            metadata = record["metadata"]
            if metadata["user_id"] != user_id:
                continue
            if not metadata["active"]:
                continue
            if metadata["expires_at"]:
                expires = datetime.fromisoformat(metadata["expires_at"])
                if expires <= datetime.utcnow():
                    continue
            ids.append(memory_id)
            documents.append(record["document"])
            metadatas.append(metadata)
            distances.append(0.1)
        return {"ids": [ids], "documents": [documents], "metadatas": [metadatas], "distances": [distances]}


def test_vector_upsert_search_update_delete_and_isolation():
    service = VectorMemoryService()
    collection = FakeChromaCollection()
    service._collection = collection
    service._embedding_function = lambda values: [[0.1] for _ in values]
    service.upsert_memory({
        "id": "m1", "user_id": "a", "content": "Prefers vegetarian meals",
        "memory_type": "long_term", "category": "dietary_preference",
        "active": True, "confidence": 0.9, "importance": 0.8,
        "created_at": datetime.utcnow(), "updated_at": datetime.utcnow(),
    })
    service.upsert_memory({
        "id": "m2", "user_id": "b", "content": "Prefers no red meat",
        "memory_type": "long_term", "category": "dietary_preference",
        "active": True, "confidence": 0.9, "importance": 0.8,
    })
    assert [item["id"] for item in service.semantic_search("a", "meal")] == ["m1"]
    assert service.semantic_search("b", "meal")[0]["id"] == "m2"
    assert service.delete_memory("m1")
    assert service.semantic_search("a", "meal") == []


def test_vector_expired_session_exclusion():
    service = VectorMemoryService()
    service._collection = FakeChromaCollection()
    service._embedding_function = lambda values: [[0.1] for _ in values]
    service.upsert_memory({
        "id": "expired", "user_id": "a", "content": "Feeling tired",
        "memory_type": "session", "category": "mood", "active": True,
        "expires_at": datetime.utcnow() - timedelta(hours=1),
    })
    assert service.semantic_search("a", "sleep") == []


def test_vector_session_deactivation():
    service = VectorMemoryService()
    service._collection = FakeChromaCollection()
    service._embedding_function = lambda values: [[0.1] for _ in values]
    service.upsert_memory({
        "id": "session-1", "user_id": "a", "content": "I slept badly last night",
        "memory_type": "session", "category": "sleep", "active": True,
    })
    assert service.deactivate_session_memories("a")
    assert service.semantic_search("a", "sleep") == []


def test_memory_vector_sync_failures_are_recorded_and_retried(monkeypatch):
    database = InMemoryAsyncDatabase()["test"]
    memory = {
        "user_id": "sync-user",
        "category": "preference",
        "content": "Test-only: prefers walking",
        "memory_type": "long_term",
        "active": True,
        "vector_sync_status": "pending_upsert",
    }

    async def verify_sync_lifecycle():
        inserted = await database.memories.insert_one(memory)
        stored = await database.memories.find_one({"_id": inserted.inserted_id})
        stored["id"] = str(inserted.inserted_id)

        monkeypatch.setattr(
            "app.services.memory_service.vector_memory_service.upsert_memory",
            lambda _: False,
        )
        assert not await sync_vector_index_entry(database, stored)
        pending = await database.memories.find_one({"_id": inserted.inserted_id})
        assert pending["vector_sync_status"] == "pending_upsert"

        monkeypatch.setattr(
            "app.services.memory_service.vector_memory_service.upsert_memory",
            lambda _: True,
        )
        await reconcile_vector_index(database, "sync-user")
        synced = await database.memories.find_one({"_id": inserted.inserted_id})
        assert synced["vector_sync_status"] == "synced"

        await database.memories.update_one(
            {"_id": inserted.inserted_id},
            {"$set": {"active": False, "vector_sync_status": "pending_delete"}},
        )
        monkeypatch.setattr(
            "app.services.memory_service.vector_memory_service.delete_memory",
            lambda _: False,
        )
        inactive = await database.memories.find_one({"_id": inserted.inserted_id})
        assert not await sync_vector_index_entry(database, inactive)
        pending_delete = await database.memories.find_one({"_id": inserted.inserted_id})
        assert pending_delete["vector_sync_status"] == "pending_delete"

        monkeypatch.setattr(
            "app.services.memory_service.vector_memory_service.delete_memory",
            lambda _: True,
        )
        await reconcile_vector_index(database, "sync-user")
        deleted = await database.memories.find_one({"_id": inserted.inserted_id})
        assert deleted["vector_sync_status"] == "synced"

        expired_document = {
            **memory,
            "content": "Expired test-only memory",
            "expires_at": datetime.utcnow() - timedelta(seconds=1),
            "vector_sync_status": "pending_upsert",
        }
        expired_result = await database.memories.insert_one(expired_document)
        await reconcile_vector_index(database, "sync-user")
        expired = await database.memories.find_one({"_id": expired_result.inserted_id})
        assert expired["active"] is False
        assert expired["vector_sync_status"] == "synced"

    asyncio.run(verify_sync_lifecycle())


def test_vector_operations_run_off_the_async_event_loop():
    thread_name = asyncio.run(run_vector_operation(lambda: threading.current_thread().name))
    assert thread_name != "MainThread"
