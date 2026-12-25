from typing import Any, Dict

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, HTTPException

from app.core.security import get_current_user
from app.database.connection import get_db
from app.services.atee import resolve_evolution_change
from app.services.memory_service import list_memories

router = APIRouter(prefix="/twin", tags=["twin"])


@router.get("")
async def get_twin(current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    try:
        user_id = ObjectId(current_user["user_id"])
    except InvalidId as exc:
        raise HTTPException(status_code=401, detail="Invalid user token") from exc
    user = await db.users.find_one({"_id": user_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    twin = await db.digital_twins.find_one({"user_id": current_user["user_id"]})
    if not twin:
        twin = {"user_id": current_user["user_id"], "derived_wellness": {}, "version": 1}
    else:
        twin = dict(twin)
    twin["id"] = str(twin.pop("_id", ""))
    twin["profile"] = {key: value for key, value in user.items() if key not in {"_id", "password_hash", "created_at"}}
    twin["goals"] = user.get("goals", [])
    twin["onboarding_completed"] = user.get("onboarding_completed", False)
    twin["long_term_memories"] = await list_memories(current_user["user_id"], "long_term")
    twin["session_memories"] = await list_memories(current_user["user_id"], "session")
    return twin


@router.get("/history")
async def twin_history(current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    events = []
    async for event in db.twin_history.find({"user_id": current_user["user_id"]}).sort("created_at", -1):
        event["id"] = str(event.pop("_id"))
        events.append(event)
    return events


@router.get("/evolution")
async def twin_evolution(limit: int = 50, current_user: Dict[str, Any] = Depends(get_current_user)):
    """Audit trail of how the ATEE changed the twin (memory_updates), newest first."""
    db = get_db()
    updates = []
    async for update in db.memory_updates.find({"user_id": current_user["user_id"]}).sort("created_at", -1):
        update["id"] = str(update.pop("_id"))
        updates.append(update)
        if len(updates) >= max(1, min(limit, 500)):
            break
    twin = await db.digital_twins.find_one({"user_id": current_user["user_id"]}) or {}
    return {"version": twin.get("version", 1), "updated_at": twin.get("updated_at"), "updates": updates}


@router.get("/evolution/pending")
async def pending_evolution_changes(current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    changes = []
    async for event in db.twin_history.find({
        "user_id": current_user["user_id"],
        "event_type": "evolution_proposed",
        "status": "pending",
    }).sort("created_at", -1):
        changes.append({
            "id": str(event["_id"]),
            "category": event["category"],
            "value": event["new_value"],
            "reason": event.get("reason"),
        })
    return changes


@router.post("/evolution/{event_id}/confirm")
async def confirm_evolution_change(event_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return await resolve_evolution_change(get_db(), current_user["user_id"], event_id, confirmed=True)


@router.post("/evolution/{event_id}/reject")
async def reject_evolution_change(event_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    return await resolve_evolution_change(get_db(), current_user["user_id"], event_id, confirmed=False)
