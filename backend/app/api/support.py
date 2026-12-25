"""Technical Support & Maintenance use cases: system and API status, model and
database maintenance, and security/event logs."""

from typing import Any, Dict

from fastapi import APIRouter, Depends, Query

from app.core.config import get_settings
from app.core.security import require_roles
from app.database.connection import get_database_client, get_db, get_raw_db
from app.services.audit import record_audit
from app.services.knowledge_retrieval import knowledge_index_status, rebuild_knowledge_index
from app.services.memory_service import reconcile_vector_index, run_vector_operation
from app.services.vector_service import vector_memory_service

router = APIRouter(prefix="/support", tags=["support"])
support_staff = require_roles("support")


@router.get("/status")
async def system_status(current_user: Dict[str, Any] = Depends(support_staff)):
    settings = get_settings()
    client = get_database_client()
    database: dict[str, Any] = {"type": "in-memory (data is not persisted)" if hasattr(client, "_store") else "mongodb"}
    if not hasattr(client, "_store"):
        try:
            await client.admin.command("ping")
            database["reachable"] = True
        except Exception as exc:  # pragma: no cover - depends on a live server
            database.update(reachable=False, error=type(exc).__name__)

    def vector_status() -> dict[str, Any]:
        collection = vector_memory_service._get_collection()
        if collection is None:
            return {"reachable": False}
        return {"reachable": True, "indexed_memories": collection.count()}

    return {
        "app": {"name": settings.app_name, "environment": settings.environment},
        "database": database,
        "vector_db": {"host": settings.chroma_host, "semantic_backend": settings.semantic_backend,
                      **(await run_vector_operation(vector_status) or {"reachable": False})},
        "llm": {"provider": "Google Gemini", "model": settings.gemini_model,
                "api_key_configured": bool(settings.gemini_api_key.strip()), "demo_mode": settings.demo_mode},
        "knowledge_base": knowledge_index_status(),
    }


@router.get("/events")
async def system_events(limit: int = Query(default=100, ge=1, le=1000), current_user: Dict[str, Any] = Depends(support_staff)):
    db = get_raw_db()
    events = []
    async for event in db.system_events.find({}).sort("created_at", -1):
        event["id"] = str(event.pop("_id"))
        events.append(event)
        if len(events) >= limit:
            break
    return {"events": events}


@router.post("/vector-index/reconcile")
async def reconcile_vectors(current_user: Dict[str, Any] = Depends(support_staff)):
    """Retry pending ChromaDB syncs for every user's memories."""
    db = get_db()
    user_ids = {str(user["_id"]) async for user in get_raw_db().users.find({})}
    for user_id in user_ids:
        await reconcile_vector_index(db, user_id)
    pending = sum([str(m.get("vector_sync_status", "")).startswith("pending")
                   async for m in get_raw_db().memories.find({})])
    await record_audit(current_user["user_id"], "vector_index_reconciled", None, {"users": len(user_ids), "still_pending": pending})
    return {"users": len(user_ids), "still_pending": pending}


@router.post("/knowledge-base/rebuild")
async def rebuild_knowledge(current_user: Dict[str, Any] = Depends(support_staff)):
    """Re-index the guideline documents used for RPE grounding."""
    result = await run_vector_operation(rebuild_knowledge_index, timeout_seconds=600)
    await record_audit(current_user["user_id"], "knowledge_base_rebuilt", None, result or {})
    return result or {"status": "failed or timed out"}
