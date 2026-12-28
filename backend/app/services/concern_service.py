"""Following a user's problem from day to day (part of the ATEE).

When someone mentions how they are ("the right side of my neck hurts"), the twin
keeps it as an open concern, whatever it is: the language model names it and
recognises later messages about the same thing, so no list of symptoms or
phrases is needed. An open concern

* tells the assistant what was already suggested, so the next answer offers
  something different instead of repeating itself;
* is asked about once on a later day ("how is your neck today?");
* is closed when the user says it is gone;
* becomes a proposal for a lasting pattern after PATTERN_MIN_DAYS different days
  (pattern_service), which the user must confirm.

Concerns are health data: encrypted, never in ChromaDB, kept only with health
consent, and dropped after PATTERN_WINDOW_DAYS days without a mention.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Optional

from app.core import clock
from app.services.pattern_service import PATTERN_CATEGORY, PATTERN_MIN_DAYS, PATTERN_WINDOW_DAYS, _consents, observe_named_state

MAX_OPEN = 5
MAX_ADVICE = 3
STATUSES = {"new", "still", "better", "worse", "gone"}


def _key(name: str) -> str:
    return " ".join(name.casefold().split())


async def open_concerns(db: Any, user: dict[str, Any], limit: int = MAX_OPEN) -> list[dict[str, Any]]:
    """The user's open concerns, most recent first."""
    if not _consents(user):
        return []
    today = clock.utcnow().date()
    oldest = (today - timedelta(days=PATTERN_WINDOW_DAYS - 1)).isoformat()
    found = []
    async for concern in db.concerns.find({"user_id": str(user["_id"]), "status": "open"}):
        if concern["last_day"] < oldest:
            await db.concerns.delete_one({"_id": concern["_id"]})
            continue
        concern["days_ago"] = (today - date.fromisoformat(concern["last_day"])).days
        concern["ask"] = concern["days_ago"] > 0 and not concern.get("asked")
        found.append(concern)
    return sorted(found, key=lambda concern: concern["last_day"], reverse=True)[:limit]


def due_concern(concerns: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The one concern to ask about in this answer, if any."""
    return next((concern for concern in concerns if concern["ask"]), None)


async def mark_asked(db: Any, concerns: list[dict[str, Any]]) -> None:
    concern = due_concern(concerns)
    if concern:
        await db.concerns.update_one({"_id": concern["_id"]}, {"$set": {"asked": True}})


async def record_concern(db: Any, user: dict[str, Any], name: str, status: str, advice: str = "",
                         source: str = "chat") -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """Store one mention. Returns (what changed, pattern proposal or None)."""
    user_id, key = str(user["_id"]), _key(name)
    if not key or not _consents(user):
        return None, None
    today = clock.utcnow().date().isoformat()
    existing = next((concern for concern in await open_concerns(db, user, 1000) if _key(concern["name"]) == key), None)
    if status == "gone":
        if existing:
            await db.concerns.update_one({"_id": existing["_id"]}, {"$set": {"status": "closed", "last_day": today}})
        async for observation in db.state_observations.find({"user_id": user_id}):
            if _key(str(observation["state_key"])) == key:  # counting starts again if it ever comes back
                await db.state_observations.delete_one({"_id": observation["_id"]})
        async for event in db.twin_history.find({"user_id": user_id, "event_type": "evolution_proposed", "status": "pending",
                                                 "category": PATTERN_CATEGORY}):
            if event.get("pattern_key") == key:  # no longer worth proposing
                await db.twin_history.update_one({"_id": event["_id"]}, {"$set": {"status": "withdrawn", "resolved_at": clock.utcnow()}})
        return (f"Noted that this has cleared up: {name}" if existing else None), None

    tried = [*(existing or {}).get("advice", []), *([advice[:300]] if advice else [])][-MAX_ADVICE:]
    days = sorted({*(existing or {}).get("days", []), today})
    if existing:
        await db.concerns.update_one({"_id": existing["_id"]}, {"$set": {
            "days": days, "last_day": today, "trend": status, "advice": tried, "asked": False}})
    else:
        await db.concerns.insert_one({"user_id": user_id, "name": name, "status": "open", "trend": status, "days": days,
                                      "last_day": today, "advice": tried, "asked": False, "created_at": clock.utcnow()})
    proposal = None
    if status != "better":  # an improvement is not another bad day
        proposal = await observe_named_state(db, user_id, key, f"Recurring {name}", source)
    text = f"Following {name} (mentioned on {len(days)} days)" if len(days) > 1 else f"Following {name}"
    return text, proposal


def concerns_prompt(concerns: list[dict[str, Any]]) -> str:
    """What the assistant should know about open concerns (data for the RPE's user prompt)."""
    if not concerns:
        return ""
    lines = []
    for concern in concerns:
        when = "today" if concern["days_ago"] == 0 else "yesterday" if concern["days_ago"] == 1 else f"{concern['days_ago']} days ago"
        line = f"- {concern['name']}: mentioned on {len(concern['days'])} day(s), last {when}"
        if concern.get("advice"):
            line += "; already suggested: " + " | ".join(concern["advice"])
        lines.append(line)
    text = ("\nProblems the user mentioned recently (they may be over; never assume they still have them):\n" + "\n".join(lines) +
            "\nIf the message is about one of these, acknowledge that it is continuing, do not repeat what was already suggested, and offer "
            f"something different. If it was mentioned on {PATTERN_MIN_DAYS - 1} or more days already, or is getting worse, also recommend "
            "seeing a healthcare professional about it.\n")
    due = due_concern(concerns)
    if due:
        text += (f"The user has not been asked about this since: {due['name']}. Unless their message already tells you, answer their question "
                 "without assuming it continues, and make your one follow-up question a kind check on whether it has cleared up, worded so that it does not assume the user still has it.\n")
    return text
