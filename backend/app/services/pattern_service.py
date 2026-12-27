"""Recurring-pattern promotion (part of the ATEE).

A temporary state ("I'm exhausted today") lives in Session Memory and expires
after 24 hours. When the same kind of state is reported on several different
days, it is a pattern worth remembering. This module:

1. records each reported state as one observation per user, state and day
   (several mentions on the same day count once);
2. when a state has been reported on at least PATTERN_MIN_DAYS different days
   within the last PATTERN_WINDOW_DAYS days, proposes saving it to Long-Term
   Memory as a recurring pattern (e.g. "Often reports feeling tired or exhausted");
3. leaves the decision to the user: nothing is saved until they confirm. After
   a decline, only days after the decline count, so the same proposal cannot
   come back until the state has again been reported on PATTERN_MIN_DAYS new days.

Patterns are health data: observations and patterns are encrypted at rest,
never written to ChromaDB, never weakened by ratings, recorded only with health
consent, and purged when that consent is withdrawn.
"""

from __future__ import annotations

import os
import re
from datetime import timedelta
from typing import Any, Optional

from bson import ObjectId
from bson.errors import InvalidId

from app.core import clock

PATTERN_CATEGORY = "health_pattern"
PATTERN_MIN_DAYS = int(os.getenv("PATTERN_MIN_DAYS", "3"))
PATTERN_WINDOW_DAYS = int(os.getenv("PATTERN_WINDOW_DAYS", "14"))

# state key -> (long-term label, detection pattern)
STATES: dict[str, tuple[str, re.Pattern[str]]] = {
    "fatigue": ("Often reports feeling tired or exhausted",
                re.compile(r"\b(tired|exhausted|exhaustion|fatigued?|drained|worn out|no energy|low energy)\b", re.I)),
    "stress": ("Often reports feeling stressed or anxious",
               re.compile(r"\b(stressed|stressful|anxious|anxiety|overwhelmed|panicky|on edge)\b", re.I)),
    "low_mood": ("Often reports low mood", re.compile(r"\b(sad|low mood|feeling low|depressed|hopeless)\b", re.I)),
    "headache": ("Often reports headaches", re.compile(r"\b(headaches?|migraines?)\b", re.I)),
    "poor_sleep": ("Often reports poor sleep",
                   re.compile(r"\b(couldn'?t sleep|can'?t sleep|slept (?:badly|poorly)|poor sleep|insomnia|didn'?t sleep)\b", re.I)),
    "unwell": ("Often reports feeling unwell", re.compile(r"\b(sick|unwell|a cold|the flu|fever|nauseous|nausea)\b", re.I)),
    "pain": ("Often reports aches or soreness", re.compile(r"\b(sore|soreness|aching|aches|back pain|joint pain|cramps)\b", re.I)),
}
LABELS = {key: label for key, (label, _) in STATES.items()}
KEY_FOR_LABEL = {label: key for key, label in LABELS.items()}


def state_keys(text: str) -> list[str]:
    return [key for key, (_, pattern) in STATES.items() if pattern.search(text or "")]


def _consents(user: Optional[dict[str, Any]]) -> bool:
    return str((user or {}).get("health_consent") or "").strip().casefold() != "no"


async def _load_user(db: Any, user_id: str) -> Optional[dict[str, Any]]:
    try:
        return await db.users.find_one({"_id": ObjectId(user_id)})
    except InvalidId:
        return None


async def observe_states(db: Any, user_id: str, text: str, source: str,
                         user: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Record the temporary states in ``text``; return a new pattern proposal, if any."""
    keys = state_keys(text)
    if not keys:
        return None
    user = user if user is not None else await _load_user(db, user_id)
    if not _consents(user):
        return None
    now = clock.utcnow()
    day = now.date().isoformat()
    proposal = None
    for key in keys:
        if not await db.state_observations.find_one({"user_id": user_id, "state_key": key, "day": day}):
            await db.state_observations.insert_one({"user_id": user_id, "state_key": key, "day": day,
                                                    "source": source, "created_at": now})
        proposal = proposal or await _maybe_propose(db, user_id, key, now)
    return proposal


async def observe_named_state(db: Any, user_id: str, key: str, label: str, source: str) -> Optional[dict[str, Any]]:
    """Record one day of a state the language model named (no fixed list); same rules as above."""
    now = clock.utcnow()
    day = now.date().isoformat()
    if not await db.state_observations.find_one({"user_id": user_id, "state_key": key, "day": day}):
        await db.state_observations.insert_one({"user_id": user_id, "state_key": key, "day": day, "source": source, "created_at": now})
    return await _maybe_propose(db, user_id, key, now, label)


async def _maybe_propose(db: Any, user_id: str, key: str, now, label: Optional[str] = None) -> Optional[dict[str, Any]]:
    label = label or LABELS[key]
    if await db.memories.find_one({"user_id": user_id, "category": PATTERN_CATEGORY, "content": label, "active": True}):
        return None  # already a long-term pattern

    last_declined: Optional[str] = None
    async for event in db.twin_history.find({"user_id": user_id, "event_type": "evolution_proposed",
                                             "category": PATTERN_CATEGORY, "pattern_key": key}):
        if event.get("status") == "pending":
            return None  # one open proposal at a time
        if event.get("status") == "rejected" and event.get("declined_day"):
            last_declined = max(last_declined or "", event["declined_day"])

    window_start = (now.date() - timedelta(days=PATTERN_WINDOW_DAYS - 1)).isoformat()
    days = sorted({obs["day"] async for obs in db.state_observations.find({"user_id": user_id, "state_key": key})
                   if obs["day"] >= window_start and (last_declined is None or obs["day"] > last_declined)})
    if len(days) < PATTERN_MIN_DAYS:
        return None

    reason = f"You mentioned this on {len(days)} different days in the last {PATTERN_WINDOW_DAYS} days."
    inserted = await db.twin_history.insert_one({
        "user_id": user_id, "event_type": "evolution_proposed", "status": "pending",
        "category": PATTERN_CATEGORY, "operation": "add", "new_value": label, "pattern_key": key,
        "reason": reason, "days": days, "source": "pattern_detection", "confidence": 0.7,
        "created_at": now, "confirmation_required": True, "confirmation_received": False,
    })
    return {"id": str(inserted.inserted_id), "category": PATTERN_CATEGORY, "value": label, "reason": reason}


async def resolve_pattern(db: Any, user_id: str, event: dict[str, Any], confirmed: bool) -> dict[str, Any]:
    """Confirm or decline a pattern proposal (called by atee.resolve_evolution_change)."""
    from app.services.memory_service import create_memory  # noqa: PLC0415 - avoids an import cycle

    now = clock.utcnow()
    if not confirmed:
        await db.twin_history.update_one({"_id": event["_id"]}, {"$set": {
            "status": "rejected", "confirmation_received": False, "resolved_at": now,
            "declined_day": now.date().isoformat(), "summary": "A suggested recurring pattern was declined.",
        }})
        return {"status": "rejected"}
    await create_memory(user_id, {
        "category": PATTERN_CATEGORY, "content": str(event["new_value"]), "memory_type": "long_term",
        "source": "pattern_detection", "confidence": 0.8, "importance": 0.85,
    })
    twin = await db.digital_twins.find_one({"user_id": user_id})
    version = int((twin or {}).get("version", 1)) + 1
    if twin:
        await db.digital_twins.update_one({"_id": twin["_id"]}, {"$set": {"version": version, "updated_at": now}})
    await db.twin_history.update_one({"_id": event["_id"]}, {"$set": {
        "status": "confirmed", "confirmation_received": True, "resolved_at": now, "version_after": version,
        "summary": "A recurring pattern was saved to your long-term profile.",
    }})
    return {"status": "confirmed", "memory_type": "long_term", "version": version}


async def purge_patterns(db: Any, user_id: str) -> None:
    """Remove raw observations when health consent is withdrawn (patterns are purged as memories)."""
    await db.state_observations.delete_many({"user_id": user_id})
    await db.concerns.delete_many({"user_id": user_id})
