"""Audit trail (accountability) and system event log (monitoring)."""

from datetime import datetime
from typing import Any, Optional

from app.database.connection import get_db


async def record_audit(actor_id: Optional[str], action: str, target: Optional[str] = None,
                       details: Optional[dict[str, Any]] = None) -> None:
    await get_db().audit_log.insert_one({
        "actor_id": actor_id, "action": action, "target": target,
        "details": details or {}, "created_at": datetime.utcnow(),
    })


async def record_system_event(level: str, source: str, message: str, details: Optional[dict[str, Any]] = None) -> None:
    """Operational events for the support team (no health data in message or details)."""
    await get_db().system_events.insert_one({
        "level": level, "source": source, "message": message[:500],
        "details": details or {}, "created_at": datetime.utcnow(),
    })
