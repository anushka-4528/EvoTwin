"""Privacy rules for health details: consent, ChromaDB, encryption and account deletion."""
import asyncio
import uuid

from fastapi.testclient import TestClient

from app.api import auth
from app.core.crypto import is_encrypted
from app.database.connection import get_db, get_raw_db
from app.main import app
from app.services import memory_service
from app.services.atee import apply_understood_updates
from app.services.understanding import parse_updates
from app.services.vector_service import VectorMemoryService, is_indexable
from tests.test_reports import _pdf_with_text

client = TestClient(app)
UPDATE = {"fact": "Has neck pain", "quote": "my neck hurts", "type": "state", "action": "add", "lasts": "today",
          "sensitive": "health", "concern": "neck pain", "status": "new"}


def _signup():
    data = client.post("/api/auth/register", json={
        "email": f"{uuid.uuid4().hex}@example.com", "password": "secret12", "full_name": "Test"}).json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data["user"]["id"]


def _docs(name, user_id):
    async def read():
        return [doc async for doc in get_raw_db()[name].find({"user_id": user_id})]
    return asyncio.run(read())


def _learn(user_id, **changes):
    signals = parse_updates([{**UPDATE, **changes}], "my neck hurts")
    return asyncio.run(apply_understood_updates(get_db(), user_id, signals, "neutral", "m1", None, "chat_message"))


class _Collection:
    def __init__(self):
        self.written, self.deleted = [], []

    def upsert(self, **kwargs):
        self.written += kwargs["documents"]

    def delete(self, ids):
        self.deleted += ids


def test_health_notes_and_report_excerpts_never_reach_chromadb():
    service, collection = VectorMemoryService(), _Collection()
    service._get_collection = lambda: collection
    service._get_embedding_function = lambda: (lambda texts: [[0.0]] * len(texts))
    for number, (category, layer) in enumerate([("state", "session"), ("current_feedback", "session"), ("medical_report_excerpt", "long_term")]):
        memory = {"id": str(number), "user_id": "u", "content": "private", "category": category, "memory_type": layer}
        assert not is_indexable(memory) and service.upsert_memory(memory)
    assert collection.written == [] and collection.deleted == ["0", "1", "2"]
    assert service.upsert_memory({"id": "3", "user_id": "u", "content": "Likes chess", "category": "preference", "memory_type": "long_term"})
    assert collection.written == ["Likes chess"]


def test_copies_indexed_earlier_are_removed(monkeypatch):
    _, user_id = _signup()
    synced = []
    monkeypatch.setattr(memory_service.vector_memory_service, "upsert_memory", lambda memory: synced.append(memory["content"]) or True)

    async def scenario():
        db = get_db()
        await db.memories.insert_one({"user_id": user_id, "category": "state", "content": "Has a cough", "memory_type": "session",
                                      "active": True, "vector_sync_status": "synced"})
        await memory_service.reconcile_vector_index(db, user_id)
        await memory_service.reconcile_vector_index(db, user_id)
    asyncio.run(scenario())
    assert synced == ["Has a cough"]  # handled once, then marked
    assert _docs("memories", user_id)[0]["vector_sync_status"] == "not_indexed"


def test_health_is_not_kept_without_consent():
    headers, user_id = _signup()
    client.put("/api/auth/me", headers=headers, json={"health_consent": "No"})
    result = _learn(user_id)
    assert not _docs("memories", user_id) and not _docs("concerns", user_id)
    assert "turned off" in result["summary"]
    upload = client.post("/api/reports", headers=headers, files={"file": ("r.pdf", _pdf_with_text(), "application/pdf")})
    assert upload.status_code == 403 and not _docs("medical_reports", user_id)
    # An ordinary temporary note is still kept.
    _learn(user_id, fact="Is at the airport", quote="my neck hurts", sensitive="none", concern=None)
    assert len(_docs("memories", user_id)) == 1


def test_withdrawing_consent_removes_health_notes(monkeypatch):
    monkeypatch.setattr(memory_service.vector_memory_service, "delete_memory", lambda memory_id: True)
    headers, user_id = _signup()
    _learn(user_id)
    assert _docs("memories", user_id) and _docs("concerns", user_id) and _docs("memory_updates", user_id)
    assert client.put("/api/auth/me", headers=headers, json={"health_consent": "No"}).status_code == 200
    for name in ("memories", "concerns", "memory_updates", "state_observations"):
        assert not _docs(name, user_id), name


def test_titles_are_encrypted_and_readable():
    headers, user_id = _signup()
    client.post("/api/chat/sessions", headers=headers, json={"title": "I have a rash"})
    assert is_encrypted(_docs("chat_sessions", user_id)[0]["title"])
    assert client.get("/api/chat/sessions", headers=headers).json()[0]["title"] == "I have a rash"


def test_deleting_the_account_removes_everything(monkeypatch):
    monkeypatch.setattr(auth.vector_memory_service, "delete_user_memories", lambda user_id: True)
    headers, user_id = _signup()
    _learn(user_id)
    client.post("/api/chat/sessions", headers=headers, json={"title": "t"})
    assert _docs("concerns", user_id)
    assert client.delete("/api/auth/me", headers=headers).status_code == 200
    left = {name for name in get_raw_db()._store if _docs(name, user_id)}
    assert not left
