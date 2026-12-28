import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from bson import ObjectId
from bson.errors import InvalidId

from app.database.connection import get_db
from app.services.vector_service import is_indexable, vector_memory_service

logger = logging.getLogger(__name__)


async def run_vector_operation(
    operation: Any,
    *args: Any,
    timeout_seconds: float = 15,
) -> Any:
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(operation, *args),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning("Vector operation timed out; synchronization remains pending.")
        return None


PROFILE_MEMORY_FIELDS = {
    "personal_information": ("full_name", "age", "gender"),
    "goal": ("goals",),
    "activity_level": ("activity_level",),
    "preferred_activity": ("preferred_activities", "activity_preferences"),
    "avoided_activity": ("avoided_activities",),
    "exercise_preference": ("exercise_preferences",),
    "dietary_preference": ("dietary_preferences", "diet_type"),
    "sleep_preference": ("sleep_hours", "sleep_quality"),
    "lifestyle": ("lifestyle_summary",),
    "health_history": ("health_history",),
    "health_condition": ("health_conditions", "health_conditions_other"),
    "health_measurement": (
        "blood_pressure_systolic", "blood_pressure_diastolic", "heart_rate", "blood_glucose",
    ),
    "allergy": ("allergies", "allergies_other"),
    "medication": ("medications_details",),
    "women_health": ("menstrual_cycle", "women_health_conditions", "women_health_conditions_other"),
}


async def get_twin_for_user(user_id: str) -> Dict[str, Any]:
    db = get_db()
    twin = await db.digital_twins.find_one({"user_id": user_id})
    if not twin:
        return {
            "user_id": user_id,
            "profile": {},
            "goals": [],
            "long_term_memories": [],
            "session_memories": [],
            "derived_wellness": {},
            "version": 1,
            "updated_at": datetime.utcnow(),
        }
    return twin


async def sync_profile_memories(
    db: Any,
    user_id: str,
    user: Dict[str, Any],
    categories: set[str],
) -> None:
    if not categories:
        return
    category_fields = {
        field: category
        for category, fields in PROFILE_MEMORY_FIELDS.items()
        if category in categories
        for field in fields
    }

    def values_for(field: str, value: Any) -> list[str]:
        if value is None or value == "" or value == []:
            return []
        if field in {"full_name", "age", "gender"}:
            return [f"{field.replace('_', ' ').title()}: {value}"]
        if field == "sleep_hours":
            return [f"Typical sleep: {value} hours"]
        if field == "blood_pressure_systolic":
            return [f"Systolic blood pressure: {value}"]
        if field == "blood_pressure_diastolic":
            return [f"Diastolic blood pressure: {value}"]
        if field == "heart_rate":
            return [f"Heart rate: {value}"]
        if field == "blood_glucose":
            return [f"Blood glucose: {value}"]
        if field == "sleep_quality":
            return [f"Typical sleep quality: {value}"]
        if field == "menstrual_cycle":
            return [f"Menstrual cycle: {value}"]
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if item and item not in {"None", "Prefer not to say"}]
        if value in {"None", "Prefer not to say"}:
            return []
        return [str(value)]

    now = datetime.utcnow()
    async for memory in db.memories.find({"user_id": user_id, "active": True}):
        if memory.get("source") not in {"onboarding", "profile_update"}:
            continue
        if memory.get("category") not in categories:
            continue
        await db.memories.update_one(
            {"_id": memory["_id"]},
            {"$set": {
                "active": False,
                "updated_at": now,
                "superseded_reason": "Profile information was edited by the user.",
                "vector_sync_status": "pending_delete",
            }},
        )
        memory["active"] = False
        memory["vector_sync_status"] = "pending_delete"
        await sync_vector_index_entry(db, memory)

    docs = []
    for field, category in category_fields.items():
        for value in values_for(field, user.get(field)):
            docs.append({
                "user_id": user_id,
                "category": category,
                "content": value,
                "memory_type": "long_term",
                "source": "profile_update",
                "source_reference": "user_profile",
                "confidence": 1.0,
                "importance": 0.8,
                "active": True,
                "vector_sync_status": "pending_upsert",
                "created_at": now,
                "updated_at": now,
                "expires_at": None,
            })
    if docs:
        inserted = await db.memories.insert_many(docs)
        for memory_id, document in zip(inserted.inserted_ids, docs):
            await sync_vector_index_entry(db, {**document, "_id": memory_id, "id": str(memory_id)})


async def sync_vector_index_entry(db: Any, memory: Dict[str, Any]) -> bool:
    memory_id = str(memory.get("id") or memory.get("_id") or "")
    if not memory_id:
        return False
    active = bool(memory.get("active", True))
    synced = (
        await run_vector_operation(vector_memory_service.upsert_memory, memory)
        if active
        else await run_vector_operation(vector_memory_service.delete_memory, memory_id)
    )
    try:
        object_id = memory.get("_id") if isinstance(memory.get("_id"), ObjectId) else ObjectId(memory_id)
    except InvalidId:
        logger.error("Cannot persist vector sync state for memory with invalid id.")
        return synced
    state = ("synced" if not active or is_indexable(memory) else "not_indexed") if synced else "pending_upsert" if active else "pending_delete"
    await db.memories.update_one({"_id": object_id}, {"$set": {"vector_sync_status": state}})
    if not synced:
        logger.warning("Vector synchronization remains pending for memory %s", memory_id)
    return synced


async def reconcile_vector_index(db: Any, user_id: str) -> None:
    now = datetime.utcnow()
    async for memory in db.memories.find({"user_id": user_id}):
        expires_at = memory.get("expires_at")
        if memory.get("active", True) and expires_at is not None and expires_at <= now:
            memory.update({"active": False, "vector_sync_status": "pending_delete"})
            await db.memories.update_one(
                {"_id": memory["_id"]},
                {"$set": {"active": False, "vector_sync_status": "pending_delete", "updated_at": now}},
            )
        state = memory.get("vector_sync_status")
        if state is None:
            state = "pending_upsert" if memory.get("active", True) else "pending_delete"
            memory["vector_sync_status"] = state
        if state == "synced" and memory.get("active", True) and not is_indexable(memory):
            state = "pending_upsert"  # indexed before private details were kept out: this removes the copy
        if state not in {"pending_upsert", "pending_delete"}:
            continue
        await sync_vector_index_entry(db, memory)


async def delete_memory_categories(db: Any, user_id: str, categories: set[str]) -> None:
    if "health_pattern" in categories:
        await db.state_observations.delete_many({"user_id": user_id})
        await db.concerns.delete_many({"user_id": user_id})
    async for memory in db.memories.find({"user_id": user_id}):
        if memory.get("category") not in categories:
            continue
        memory_id = str(memory.get("_id") or memory.get("id") or "")
        if not memory_id or not await run_vector_operation(vector_memory_service.delete_memory, memory_id):
            raise RuntimeError("Unable to remove a sensitive memory from the semantic index.")
        await db.memories.delete_one({"_id": memory["_id"], "user_id": user_id})

    async for update in db.memory_updates.find({"user_id": user_id}):
        if update.get("memory_key") in categories:
            await db.memory_updates.delete_one({"_id": update["_id"], "user_id": user_id})
    async for event in db.twin_history.find({"user_id": user_id}):
        source = event.get("source")
        if event.get("category") in categories or source == "confirmed_medical_report":
            await db.twin_history.delete_one({"_id": event["_id"], "user_id": user_id})


async def create_memory(user_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    db = get_db()
    now = datetime.utcnow()
    memory_type = payload.get("memory_type", "long_term")
    if memory_type not in {"long_term", "session"}:
        raise ValueError("memory_type must be 'long_term' or 'session'")
    content = str(payload["content"]).strip()
    existing = await db.memories.find_one({
        "user_id": user_id,
        "category": payload["category"],
        "content": content,
        "memory_type": memory_type,
        "active": True,
    })
    if existing:
        existing["id"] = str(existing["_id"])
        if existing.get("vector_sync_status") != "synced":
            await sync_vector_index_entry(db, existing)
            existing = await db.memories.find_one({"_id": existing["_id"]})
            existing["id"] = str(existing["_id"])
        return existing
    expires_at = payload.get("expires_at")
    if memory_type == "session" and expires_at is None:
        expires_at = now + timedelta(hours=24)
    doc = {
        "user_id": user_id,
        "category": payload["category"],
        "content": content,
        "memory_type": memory_type,
        "source": payload.get("source", "user_input"),
        "confidence": float(payload.get("confidence", 0.5)),
        "importance": float(payload.get("importance", 0.5)),
        "active": True,
        "vector_sync_status": "pending_upsert",
        "created_at": now,
        "updated_at": now,
        "expires_at": expires_at,
    }
    if payload.get("source_reference"):
        doc["source_reference"] = str(payload["source_reference"])
    result = await db.memories.insert_one(doc)
    stored = await db.memories.find_one({"_id": result.inserted_id})
    stored["id"] = str(stored["_id"])
    await sync_vector_index_entry(db, stored)
    stored = await db.memories.find_one({"_id": result.inserted_id})
    stored["id"] = str(stored["_id"])
    twin = await db.digital_twins.find_one({"user_id": user_id})
    version_before = int(twin.get("version", 1)) if twin else None
    version_after = version_before
    if twin:
        version_after = version_before + 1
        await db.digital_twins.update_one(
            {"_id": twin["_id"]},
            {"$set": {"updated_at": doc["updated_at"], "version": version_after}},
        )
    await db.twin_history.insert_one({
        "user_id": user_id,
        "event_type": "memory_added",
        "memory_id": str(result.inserted_id),
        "category": doc["category"],
        "memory_type": memory_type,
        "source": doc["source"],
        "source_reference": doc.get("source_reference"),
        "confidence": doc["confidence"],
        "created_at": doc["created_at"],
        "confirmation_required": False,
        "confirmation_received": True,
        "version_before": version_before,
        "version_after": version_after,
        "summary": "A note for today was saved." if memory_type == "session" else "A preference was saved for future suggestions.",
    })
    if memory_type == "session":
        # Notes about how the user feels count towards recurring-pattern detection.
        from app.services.pattern_service import observe_states  # noqa: PLC0415 - avoids an import cycle

        stored["pattern_proposal"] = await observe_states(db, user_id, content, "note")
    return stored


async def list_memories(user_id: str, memory_type: Optional[str] = None) -> List[Dict[str, Any]]:
    db = get_db()
    await reconcile_vector_index(db, user_id)
    query = {"user_id": user_id, "active": True}
    if memory_type:
        query["memory_type"] = memory_type
    records = []
    now = datetime.utcnow()
    async for item in db.memories.find(query):
        expires_at = item.get("expires_at")
        if expires_at is not None and expires_at <= now:
            continue
        record = dict(item)
        record["id"] = str(record.pop("_id"))
        records.append(record)
    return records


async def delete_memory(user_id: str, memory_id: str) -> None:
    db = get_db()
    try:
        object_id = ObjectId(memory_id)
    except InvalidId:
        return
    now = datetime.utcnow()
    memory = await db.memories.find_one({"_id": object_id, "user_id": user_id})
    if memory and memory.get("active", True):
        await db.memories.update_one(
            {"_id": object_id, "user_id": user_id},
            {"$set": {"active": False, "updated_at": now, "vector_sync_status": "pending_delete"}},
        )
        memory.update({"active": False, "updated_at": now, "vector_sync_status": "pending_delete"})
        await sync_vector_index_entry(db, memory)
        await _record_twin_change(db, user_id, "memory_archived", "A saved preference was removed.", now)


async def clear_session_memories(user_id: str) -> int:
    db = get_db()
    now = datetime.utcnow()
    cleared = 0
    async for memory in db.memories.find({"user_id": user_id, "memory_type": "session", "active": True}):
        await db.memories.update_one(
            {"_id": memory["_id"]},
            {"$set": {"active": False, "updated_at": now, "vector_sync_status": "pending_delete"}},
        )
        memory.update({"active": False, "updated_at": now, "vector_sync_status": "pending_delete"})
        await sync_vector_index_entry(db, memory)
        cleared += 1
    if cleared:
        await _record_twin_change(db, user_id, "session_memory_cleared", "Notes for today were cleared.", now)
    return cleared


async def _record_twin_change(db: Any, user_id: str, event_type: str, summary: str, timestamp: datetime) -> None:
    twin = await db.digital_twins.find_one({"user_id": user_id})
    if twin:
        await db.digital_twins.update_one(
            {"_id": twin["_id"]},
            {"$set": {"updated_at": timestamp, "version": twin.get("version", 1) + 1}},
        )
    await db.twin_history.insert_one({
        "user_id": user_id,
        "event_type": event_type,
        "summary": summary,
        "created_at": timestamp,
    })


async def approve_memory(user_id: str, memory_id: str) -> Dict[str, Any]:
    db = get_db()
    doc = await db.memories.find_one({"_id": memory_id, "user_id": user_id})
    if doc:
        await db.memories.update_one({"_id": memory_id}, {"$set": {"active": True, "updated_at": datetime.utcnow()}})
        return {"status": "approved"}
    return {"status": "not_found"}
