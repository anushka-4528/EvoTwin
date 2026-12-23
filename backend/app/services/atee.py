import re
from datetime import datetime, timedelta
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException

from app.services.memory_service import create_memory, sync_vector_index_entry


AVOID_PATTERN = re.compile(
    r"\b(?:i\s+)?(?:do not like|don't like|dislike|avoid|hate|can't stand|"
    r"no longer enjoy|no longer like)\s+"
    r"(?:doing\s+)?([^.!?;,]+)",
    re.IGNORECASE,
)
PREFER_PATTERN = re.compile(
    r"\b(?:i\s+)?(?:prefer|love|enjoy|(?<!don't )(?<!do not )like)\s+"
    r"(?:doing\s+)?([^.!?;,]+)",
    re.IGNORECASE,
)
PREFER_OVER_PATTERN = re.compile(
    r"\bi\s+(?:prefer|like)\s+([^.!?;,]+?)\s+over\s+([^.!?;,]+)",
    re.IGNORECASE,
)
TEMPORARY_SYMPTOM_PATTERN = re.compile(
    r"\b(?:i\s+(?:have|had|feel|am feeling)|i've been having)\s+"
    r"(?:a\s+)?(headache|pain|soreness|nausea|fatigue|dizziness|low energy)\b",
    re.IGNORECASE,
)
SLEEP_PATTERN = re.compile(
    r"\b(?:i\s+)?(?:slept|have been sleeping)\s+(?:very\s+)?"
    r"(?:badly|poorly|well|better|worse|less|more)\b",
    re.IGNORECASE,
)
ALLERGY_CORRECTION_PATTERN = re.compile(
    r"\b(?:i(?:'m| am) not allergic to|i don't have that allergy anymore|"
    r"i no longer have an allergy to)\s+([^.!?;,]+)",
    re.IGNORECASE,
)
AMBIGUOUS_ALLERGY_CORRECTION_PATTERN = re.compile(
    r"\b(?:i don't have that allergy anymore|i am not allergic anymore|"
    r"i'm not allergic anymore)\b",
    re.IGNORECASE,
)
ALLERGY_PATTERN = re.compile(
    r"\b(?:i(?:'m| am) allergic to|i have an allergy to)\s+([^.!?;,]+)",
    re.IGNORECASE,
)
DIET_CHANGE_PATTERN = re.compile(
    r"\b(?:i no longer eat|i stopped eating|i have stopped eating)\s+"
    r"([^.!?;,]+)|\b(?:i switched to|i've switched to|i now follow)\s+"
    r"(?:a\s+)?(vegetarian|vegan|pescatarian|dairy[- ]free|gluten[- ]free)\b",
    re.IGNORECASE,
)
TRAILING_FILLERS = re.compile(r"\s+(?:either|too|as well|also|anymore)$", re.IGNORECASE)
GENERAL_FEEDBACK_PATTERN = re.compile(
    r"\b(?:not helpful|irrelevant|inaccurate|wrong answer|not personalized|"
    r"didn't help|doesn't help|unhelpful)\b",
    re.IGNORECASE,
)
ACTIVITY_TERMS = re.compile(
    r"\b(?:walk(?:ing)?|run(?:ning)?|jog(?:ging)?|cycl(?:e|ing)|bike|"
    r"swim(?:ming)?|yoga|pilates|hiking|dance|strength training|workout|"
    r"exercise|basketball|football|tennis|sports?)\b",
    re.IGNORECASE,
)


def _clean_value(value: str) -> str:
    value = TRAILING_FILLERS.sub("", value.strip(" .\t\n"))
    value = re.sub(r"^(?:to\s+)?", "", value).strip()
    return value[:80].strip()


def classify_activity_feedback(text: str) -> list[dict[str, str]]:
    changes: list[dict[str, str]] = []
    comparative = PREFER_OVER_PATTERN.search(text)
    if comparative:
        preferred = _clean_value(comparative.group(1))
        avoided = _clean_value(comparative.group(2))
        if preferred and avoided and ACTIVITY_TERMS.search(f"{preferred} {avoided}"):
            return [
                {"category": "preferred_activities", "activity": preferred[:1].upper() + preferred[1:]},
                {"category": "avoided_activities", "activity": avoided[:1].upper() + avoided[1:]},
            ]
    for category, pattern in (
        ("avoided_activities", AVOID_PATTERN),
        ("preferred_activities", PREFER_PATTERN),
    ):
        for match in pattern.finditer(text):
            activity = _clean_value(match.group(1))
            if activity and ACTIVITY_TERMS.search(activity):
                changes.append({"category": category, "activity": activity[:1].upper() + activity[1:]})
    return changes


def _pending_change(
    category: str,
    operation: str,
    value: str,
    reason: str,
    confidence: float,
) -> dict[str, Any]:
    return {
        "category": category,
        "operation": operation,
        "value": value,
        "reason": reason,
        "confidence": confidence,
        "requires_confirmation": True,
    }


def classify_feedback(text: str) -> dict[str, Any]:
    """Classify explicit user statements without promoting vague feedback to profile facts."""
    activity_changes = classify_activity_feedback(text)
    preferred = {change["activity"].casefold() for change in activity_changes if change["category"] == "preferred_activities"}
    avoided = {change["activity"].casefold() for change in activity_changes if change["category"] == "avoided_activities"}
    if preferred.intersection(avoided):
        return {
            "classification": "contradiction",
            "memory_type": None,
            "activity_changes": [],
            "pending_change": None,
            "clarification_required": "That feedback contains conflicting activity preferences. Which should I remember?",
        }
    if activity_changes:
        return {
            "classification": "preference_correction",
            "memory_type": "long_term",
            "activity_changes": activity_changes,
            "pending_change": None,
            "clarification_required": None,
        }

    match = ALLERGY_CORRECTION_PATTERN.search(text)
    if match:
        value = _clean_value(match.group(1))
        if value:
            return {
                "classification": "sensitive_correction",
                "memory_type": None,
                "activity_changes": [],
                "pending_change": _pending_change(
                    "allergies", "remove", value,
                    "A user-reported allergy correction requires confirmation.", 0.8,
                ),
            }

    if AMBIGUOUS_ALLERGY_CORRECTION_PATTERN.search(text):
        return {
            "classification": "needs_clarification",
            "memory_type": None,
            "activity_changes": [],
            "pending_change": None,
            "clarification_required": "Which allergy should be corrected?",
        }

    match = ALLERGY_PATTERN.search(text)
    if match:
        value = _clean_value(match.group(1))
        if value:
            return {
                "classification": "sensitive_change",
                "memory_type": None,
                "activity_changes": [],
                "pending_change": _pending_change(
                    "allergies", "add", value,
                    "A user-reported allergy requires confirmation before changing the profile.", 0.8,
                ),
            }

    match = DIET_CHANGE_PATTERN.search(text)
    if match:
        value = _clean_value(match.group(1) or match.group(2) or "")
        if value:
            if match.group(1):
                value = f"Avoid {value}"
            return {
                "classification": "persistent_lifestyle_change",
                "memory_type": None,
                "activity_changes": [],
                "pending_change": _pending_change(
                    "dietary_preferences", "add", value,
                    "A persistent dietary change requires confirmation.", 0.8,
                ),
            }

    if TEMPORARY_SYMPTOM_PATTERN.search(text):
        memory_type = "session"
        expiry = timedelta(days=7) if re.search(r"\bthis week|past few days\b", text, re.I) else timedelta(hours=24)
        return {
            "classification": "temporary_circumstance",
            "memory_type": memory_type,
            "activity_changes": [],
            "session_memory": {
                "category": "symptom",
                "content": text.strip(),
                "expiry": expiry,
                "confidence": 0.75,
            },
            "pending_change": None,
        }

    if SLEEP_PATTERN.search(text):
        expiry = timedelta(days=7) if re.search(r"\bthis week|past few days\b", text, re.I) else timedelta(hours=24)
        return {
            "classification": "temporary_circumstance",
            "memory_type": "session",
            "activity_changes": [],
            "session_memory": {
                "category": "sleep",
                "content": text.strip(),
                "expiry": expiry,
                "confidence": 0.75,
            },
            "pending_change": None,
        }

    return {
        "classification": "general_feedback" if GENERAL_FEEDBACK_PATTERN.search(text) else "unclassified",
        "memory_type": None,
        "activity_changes": [],
        "pending_change": None,
        "clarification_required": None,
    }


async def _record_evolution(
    db: Any,
    user_id: str,
    *,
    category: str,
    previous_value: Any,
    new_value: Any,
    reason: str,
    confidence: float,
    version_before: int,
    version_after: int,
    memory_type: str = "long_term",
) -> None:
    await db.twin_history.insert_one({
        "user_id": user_id,
        "event_type": "memory_evolved",
        "category": category,
        "memory_type": memory_type,
        "previous_value": previous_value,
        "new_value": new_value,
        "reason": reason,
        "source": "chat_feedback",
        "confidence": confidence,
        "created_at": datetime.utcnow(),
        "confirmation_required": False,
        "confirmation_received": False,
        "version_before": version_before,
        "version_after": version_after,
        "summary": "A saved preference was updated from your feedback.",
    })


async def _store_pending_change(
    db: Any,
    user_id: str,
    user: dict[str, Any],
    proposed: dict[str, Any],
) -> dict[str, str]:
    existing = await db.twin_history.find_one({
        "user_id": user_id,
        "event_type": "evolution_proposed",
        "status": "pending",
        "category": proposed["category"],
        "memory_type": "long_term",
        "new_value": proposed["value"],
    })
    if existing:
        return {
            "id": str(existing["_id"]),
            "category": proposed["category"],
            "value": proposed["value"],
            "message": "Please confirm before this persistent or sensitive profile change is saved.",
        }
    twin = await db.digital_twins.find_one({"user_id": user_id})
    event = {
        "user_id": user_id,
        "event_type": "evolution_proposed",
        "status": "pending",
        "category": proposed["category"],
        "operation": proposed["operation"],
        "previous_value": user.get(proposed["category"], []),
        "new_value": proposed["value"],
        "reason": proposed["reason"],
        "source": "chat_feedback",
        "confidence": proposed["confidence"],
        "created_at": datetime.utcnow(),
        "confirmation_required": True,
        "confirmation_received": False,
        "version_before": int(twin.get("version", 1)) if twin else 1,
        "version_after": None,
        "summary": "A profile change is waiting for your confirmation.",
    }
    inserted = await db.twin_history.insert_one(event)
    return {
        "id": str(inserted.inserted_id),
        "category": proposed["category"],
        "value": proposed["value"],
        "message": "Please confirm before this persistent or sensitive profile change is saved.",
    }


async def _upsert_activity_change(db: Any, user_id: str, user: dict[str, Any], change: dict[str, str]) -> bool:
    field = change["category"]
    activity = change["activity"]
    opposite_field = "avoided_activities" if field == "preferred_activities" else "preferred_activities"
    current = list(user.get(field) or [])
    updated = [item for item in current if str(item).casefold() != activity.casefold()]
    updated.append(activity)
    opposite = list(user.get(opposite_field) or [])
    revised_opposite = [item for item in opposite if str(item).casefold() != activity.casefold()]
    if updated == current and revised_opposite == opposite:
        return False

    version_before = 1
    twin = await db.digital_twins.find_one({"user_id": user_id})
    if twin:
        version_before = int(twin.get("version", 1))

    await db.users.update_one(
        {"_id": user["_id"]},
        {"$set": {field: updated, opposite_field: revised_opposite}},
    )
    user[field] = updated
    user[opposite_field] = revised_opposite
    if twin:
        profile = dict(twin.get("profile") or {})
        profile[field] = updated
        profile[opposite_field] = revised_opposite
        await db.digital_twins.update_one(
            {"_id": twin["_id"]},
            {"$set": {"profile": profile, "updated_at": datetime.utcnow(), "version": version_before + 1}},
        )

    opposite_category = "avoided_activity" if opposite_field == "avoided_activities" else "preferred_activity"
    async for old in db.memories.find({"user_id": user_id, "active": True}):
        if old.get("category") not in {opposite_field, opposite_category} or str(old.get("content", "")).casefold() != activity.casefold():
            continue
        await db.memories.update_one(
            {"_id": old["_id"]},
            {"$set": {
                "active": False,
                "updated_at": datetime.utcnow(),
                "superseded_reason": "User stated the opposite preference.",
                "vector_sync_status": "pending_delete",
            }},
        )
        old.update({"active": False, "vector_sync_status": "pending_delete"})
        await sync_vector_index_entry(db, old)

    memory_category = "preferred_activity" if field == "preferred_activities" else "avoided_activity"
    existing = await db.memories.find_one({
        "user_id": user_id,
        "category": memory_category,
        "content": activity,
        "active": True,
    })
    if existing and existing.get("expires_at") and existing["expires_at"] <= datetime.utcnow():
        existing = None
    if not existing:
        await create_memory(user_id, {
            "category": memory_category,
            "content": activity,
            "memory_type": "long_term",
            "source": "chat_feedback",
            "confidence": 0.85,
            "importance": 0.8,
        })

    latest_twin = await db.digital_twins.find_one({"user_id": user_id})
    version_after = int(latest_twin.get("version", version_before)) if latest_twin else version_before
    await _record_evolution(
        db, user_id, category=field, previous_value=current, new_value=updated,
        reason="The user explicitly stated an activity preference.",
        confidence=0.85, version_before=version_before, version_after=version_after,
    )
    return True


async def apply_user_feedback(db: Any, user_id: str, correction: str) -> dict[str, Any]:
    try:
        user_object_id = ObjectId(user_id)
    except InvalidId as exc:
        raise HTTPException(status_code=401, detail="Invalid user token") from exc
    user = await db.users.find_one({"_id": user_object_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    classification = classify_feedback(correction)
    result: dict[str, Any] = {
        "classification": classification["classification"],
        "applied_changes": [],
        "pending_change": None,
        "memory_type": classification["memory_type"],
        "clarification_required": classification.get("clarification_required"),
    }
    if classification["pending_change"]:
        result["pending_change"] = await _store_pending_change(
            db, user_id, user, classification["pending_change"],
        )
        return result

    session_memory = classification.get("session_memory")
    if session_memory:
        existing = await db.memories.find_one({
            "user_id": user_id,
            "category": session_memory["category"],
            "content": session_memory["content"],
            "memory_type": "session",
            "active": True,
        })
        if not existing:
            twin = await db.digital_twins.find_one({"user_id": user_id})
            version_before = int(twin.get("version", 1)) if twin else 1
            await create_memory(user_id, {
                "category": session_memory["category"],
                "content": session_memory["content"],
                "memory_type": "session",
                "source": "chat_feedback",
                "confidence": session_memory["confidence"],
                "importance": 0.5,
                "expires_at": datetime.utcnow() + session_memory["expiry"],
            })
            updated_twin = await db.digital_twins.find_one({"user_id": user_id})
            version_after = int(updated_twin.get("version", version_before)) if updated_twin else version_before
            await _record_evolution(
                db,
                user_id,
                category=session_memory["category"],
                previous_value=None,
                new_value=session_memory["content"],
                reason="The user reported a temporary circumstance.",
                confidence=session_memory["confidence"],
                memory_type="session",
                version_before=version_before,
                version_after=version_after,
            )
        result["memory_type"] = "session"
        return result

    for change in classification["activity_changes"]:
        opposite_field = "avoided_activities" if change["category"] == "preferred_activities" else "preferred_activities"
        if any(str(value).casefold() == change["activity"].casefold() for value in user.get(opposite_field, [])):
            result["classification"] = "contradiction"
            result["memory_type"] = None
            result["pending_change"] = await _store_pending_change(db, user_id, user, _pending_change(
                change["category"], "add", change["activity"],
                "The proposed activity preference conflicts with an existing profile preference.", 0.8,
            ))
            return result
        if await _upsert_activity_change(db, user_id, user, change):
            result["applied_changes"].append(change)
    return result


async def resolve_evolution_change(
    db: Any,
    user_id: str,
    event_id: str,
    *,
    confirmed: bool,
) -> dict[str, Any]:
    try:
        object_id = ObjectId(event_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="Proposed change not found") from exc

    event = await db.twin_history.find_one({
        "_id": object_id,
        "user_id": user_id,
        "event_type": "evolution_proposed",
        "status": "pending",
    })
    if not event:
        raise HTTPException(status_code=404, detail="Proposed change not found")

    now = datetime.utcnow()
    if not confirmed:
        await db.twin_history.update_one(
            {"_id": object_id, "user_id": user_id},
            {"$set": {
                "status": "rejected",
                "confirmation_received": False,
                "resolved_at": now,
                "summary": "A proposed profile change was declined.",
            }},
        )
        return {"status": "rejected"}

    field = event["category"]
    operation = event["operation"]
    activity_fields = {"preferred_activities", "avoided_activities"}
    if field not in {"allergies", "dietary_preferences"} | activity_fields or operation not in {"add", "remove"}:
        raise HTTPException(status_code=400, detail="Unsupported profile change")

    user_object_id = ObjectId(user_id)
    user = await db.users.find_one({"_id": user_object_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    proposed_value = str(event["new_value"])
    profile_updates: dict[str, list[str]] = {}
    if field in activity_fields:
        opposite_field = "avoided_activities" if field == "preferred_activities" else "preferred_activities"
        values = list(user.get(field) or [])
        opposite_values = list(user.get(opposite_field) or [])
        if not any(str(value).casefold() == proposed_value.casefold() for value in values):
            values.append(proposed_value)
        opposite_values = [value for value in opposite_values if str(value).casefold() != proposed_value.casefold()]
        profile_updates = {field: values, opposite_field: opposite_values}
    else:
        values = list(user.get(field) or [])
        if operation == "add":
            if not any(str(value).casefold() == proposed_value.casefold() for value in values):
                values.append(proposed_value)
        else:
            values = [value for value in values if str(value).casefold() != proposed_value.casefold()]
        profile_updates = {field: values}

    await db.users.update_one({"_id": user_object_id}, {"$set": profile_updates})

    category = (
        "preferred_activity" if field == "preferred_activities"
        else "avoided_activity" if field == "avoided_activities"
        else "allergy" if field == "allergies"
        else "dietary_preference"
    )
    if field in activity_fields:
        opposite_category = "avoided_activity" if field == "preferred_activities" else "preferred_activity"
        async for memory in db.memories.find({"user_id": user_id, "active": True}):
            if memory.get("category") != opposite_category or str(memory.get("content", "")).casefold() != proposed_value.casefold():
                continue
            await db.memories.update_one(
                {"_id": memory["_id"]},
                {"$set": {
                    "active": False,
                    "updated_at": now,
                    "superseded_reason": "Confirmed activity preference correction.",
                    "vector_sync_status": "pending_delete",
                }},
            )
            memory.update({"active": False, "vector_sync_status": "pending_delete"})
            await sync_vector_index_entry(db, memory)
        memory_content = proposed_value
        memory_category = category
    elif operation == "remove":
        async for memory in db.memories.find({"user_id": user_id, "active": True}):
            if memory.get("category") != category or str(memory.get("content", "")).casefold() != proposed_value.casefold():
                continue
            await db.memories.update_one(
                {"_id": memory["_id"]},
                {"$set": {
                    "active": False,
                    "updated_at": now,
                    "superseded_reason": "Confirmed user correction.",
                    "vector_sync_status": "pending_delete",
                }},
            )
            memory.update({"active": False, "vector_sync_status": "pending_delete"})
            await sync_vector_index_entry(db, memory)
        memory_content = f"User reports no longer having an allergy to {proposed_value}."
        memory_category = "allergy_correction"
    else:
        memory_content = proposed_value
        memory_category = category
    memory_doc = {
        "user_id": user_id,
        "category": memory_category,
        "content": memory_content,
        "memory_type": "long_term",
        "source": "confirmed_chat_feedback",
        "confidence": float(event.get("confidence", 0.8)),
        "importance": 0.8,
        "active": True,
        "vector_sync_status": "pending_upsert",
        "created_at": now,
        "updated_at": now,
        "expires_at": None,
    }
    existing_memory = await db.memories.find_one({
        "user_id": user_id,
        "category": memory_category,
        "content": memory_content,
        "active": True,
    })
    if existing_memory:
        await sync_vector_index_entry(db, existing_memory)
    else:
        inserted_memory = await db.memories.insert_one(memory_doc)
        await sync_vector_index_entry(
            db,
            {**memory_doc, "id": str(inserted_memory.inserted_id), "_id": inserted_memory.inserted_id},
        )

    twin = await db.digital_twins.find_one({"user_id": user_id})
    version_before = int(twin.get("version", event.get("version_before", 1))) if twin else int(event.get("version_before", 1))
    version_after = version_before + 1
    if twin:
        profile = dict(twin.get("profile") or {})
        profile.update(profile_updates)
        await db.digital_twins.update_one(
            {"_id": twin["_id"]},
            {"$set": {"profile": profile, "updated_at": now, "version": version_after}},
        )
    await db.twin_history.update_one(
        {"_id": object_id, "user_id": user_id},
        {"$set": {
            "status": "confirmed",
            "confirmation_received": True,
            "resolved_at": now,
            "updated_at": now,
            "version_before": version_before,
            "version_after": version_after,
            "summary": "Your confirmed profile change was saved.",
        }},
    )
    return {"status": "confirmed", "memory_type": "long_term", "version": version_after}
