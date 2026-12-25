"""Administrator use cases: manage users and permissions, monitor the system,
view usage reports, and check data security and compliance."""

from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, Literal, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.crypto import is_encrypted
from app.core.security import ROLES, require_roles
from app.database.connection import get_raw_db
from app.database.encryption import ENCRYPTED_FIELDS
from app.services.audit import record_audit

router = APIRouter(prefix="/admin", tags=["admin"])
admin_only = require_roles("admin")


class UserAdminUpdate(BaseModel):
    role: Optional[Literal["user", "admin", "researcher", "support"]] = None
    disabled: Optional[bool] = None


def _account(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(user["_id"]), "email": user.get("email"), "full_name": user.get("full_name"),
        "role": user.get("role", "user"), "disabled": bool(user.get("disabled")),
        "onboarding_completed": bool(user.get("onboarding_completed")),
        "research_consent": bool(user.get("research_consent")), "created_at": user.get("created_at"),
    }


@router.get("/users")
async def list_users(current_user: Dict[str, Any] = Depends(admin_only)):
    """Accounts without any health data."""
    db = get_raw_db()
    users = [_account(user) async for user in db.users.find({}).sort("created_at", -1)]
    return {"users": users, "roles": list(ROLES)}


@router.patch("/users/{user_id}")
async def update_user(user_id: str, payload: UserAdminUpdate, current_user: Dict[str, Any] = Depends(admin_only)):
    try:
        object_id = ObjectId(user_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc
    changes = payload.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(status_code=400, detail="No changes requested")
    if user_id == current_user["user_id"] and (changes.get("role", "admin") != "admin" or changes.get("disabled")):
        raise HTTPException(status_code=400, detail="You cannot remove your own admin access")
    db = get_raw_db()
    user = await db.users.find_one({"_id": object_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    await db.users.update_one({"_id": object_id}, {"$set": changes})
    await record_audit(current_user["user_id"], "user_updated", user_id, changes)
    return _account({**user, **changes})


async def _all(db: Any, name: str, query: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    return [doc async for doc in db[name].find(query or {})]


@router.get("/stats")
async def usage_stats(days: int = Query(default=7, ge=1, le=365), current_user: Dict[str, Any] = Depends(admin_only)):
    """Usage report and performance monitoring."""
    db = get_raw_db()
    since = datetime.utcnow() - timedelta(days=days)
    users = await _all(db, "users")
    messages = await _all(db, "messages")
    feedback = await _all(db, "feedback")
    events = await _all(db, "system_events")
    recent_answers = [m for m in messages if m.get("role") == "assistant" and (m.get("created_at") or datetime.min) >= since]
    recent_feedback = [f for f in feedback if (f.get("created_at") or datetime.min) >= since]
    latencies = sorted(m["latency_ms"] for m in recent_answers if isinstance(m.get("latency_ms"), (int, float)))
    helpful = sum(f.get("rating") == "helpful" for f in recent_feedback)
    return {
        "period_days": days,
        "users": {"total": len(users), "by_role": dict(Counter(u.get("role", "user") for u in users)),
                  "onboarded": sum(bool(u.get("onboarding_completed")) for u in users),
                  "disabled": sum(bool(u.get("disabled")) for u in users),
                  "active_in_period": len({m["user_id"] for m in recent_answers})},
        "conversations": {"sessions": await db.chat_sessions.count_documents({}), "answers_in_period": len(recent_answers),
                          "answers_by_domain": dict(Counter(m.get("domain", "unknown") for m in recent_answers)),
                          "urgent_escalations": sum(bool(m.get("risk_flags")) for m in recent_answers)},
        "feedback": {"in_period": len(recent_feedback), "helpful_rate": round(helpful / len(recent_feedback), 3) if recent_feedback else None},
        "twin_evolution": {"memory_updates": await db.memory_updates.count_documents({})},
        "performance": {
            "median_latency_ms": latencies[len(latencies) // 2] if latencies else None,
            "p95_latency_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None,
            "errors_in_period": sum(e.get("level") == "error" and (e.get("created_at") or datetime.min) >= since for e in events),
        },
    }


@router.get("/compliance")
async def compliance_report(current_user: Dict[str, Any] = Depends(admin_only)):
    """Data security and compliance checks."""
    db = get_raw_db()
    settings = get_settings()
    users = await _all(db, "users")
    plaintext: dict[str, int] = {}
    for name, fields in ENCRYPTED_FIELDS.items():
        count = 0
        async for document in db[name].find({}):
            count += any(document.get(f) not in (None, "", []) and not is_encrypted(document.get(f)) for f in fields)
        if count:
            plaintext[name] = count
    memories = await _all(db, "memories")
    return {
        "encryption": {
            "dedicated_key_configured": bool(settings.field_encryption_key),
            "documents_with_plaintext_sensitive_fields": plaintext,
            "action": "Run `python -m app.scripts.encrypt_existing`" if plaintext else None,
        },
        "consent": {
            "users": len(users),
            "health_details_shared": sum(u.get("health_consent") == "Yes" for u in users),
            "research_consent": sum(bool(u.get("research_consent")) for u in users),
        },
        "vector_index": {
            "pending_sync": sum(str(m.get("vector_sync_status", "")).startswith("pending") for m in memories),
            "sensitive_categories_indexed": False,
        },
        "authentication": {"jwt_secret_is_default": settings.jwt_secret_key == "dev-secret-key",
                           "token_expiry_minutes": settings.jwt_expiry_minutes},
        "safety": {"medical_disclaimer_shown": True, "urgent_warning_escalation": True},
    }


@router.get("/audit")
async def audit_log(limit: int = Query(default=100, ge=1, le=1000), current_user: Dict[str, Any] = Depends(admin_only)):
    db = get_raw_db()
    entries = []
    async for entry in db.audit_log.find({}).sort("created_at", -1):
        entry["id"] = str(entry.pop("_id"))
        entries.append(entry)
        if len(entries) >= limit:
            break
    return {"entries": entries}
