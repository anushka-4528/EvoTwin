"""Researcher use cases: analyse personalization effectiveness and export
anonymized data for research.

Privacy rules:
* Only users who opted in (``research_consent``) are included.
* Users appear under a keyed pseudonym (HMAC of their id), never their id,
  name or email; ages are reported in 10-year bands.
* No free text (questions, answers, notes, memory values) leaves the system:
  only structure (domains, context keys and scores, ratings, twin actions).
* Breakdowns and exports are refused for cohorts smaller than MIN_COHORT.
* Every export is written to the audit log.
"""

import csv
import hashlib
import json
import hmac
import io
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.security import get_current_user, require_roles
from app.database.connection import get_db, get_raw_db
from app.evaluation.context_eval import run
from app.services.audit import record_audit

router = APIRouter(prefix="/research", tags=["research"])
researchers = require_roles("researcher")
EVALUATION_REPORT_PATH = Path(__file__).resolve().parents[2] / "data" / "evaluation_report.json"
MIN_COHORT = 5


def _pseudonym(user_id: str) -> str:
    settings = get_settings()
    secret = settings.research_pseudonym_secret or f"pseudonym:{settings.jwt_secret_key}"
    return "p_" + hmac.new(secret.encode(), user_id.encode(), hashlib.sha256).hexdigest()[:12]


def _age_band(age: Any) -> str | None:
    return f"{int(age) // 10 * 10}-{int(age) // 10 * 10 + 9}" if isinstance(age, (int, float)) else None


async def _cohort() -> dict[str, dict[str, Any]]:
    return {str(user["_id"]): user async for user in get_raw_db().users.find({"research_consent": True})}


async def _records(cohort: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One anonymized record per assistant answer from consenting users."""
    db = get_db()
    feedback_by_response: dict[str, dict[str, Any]] = {}
    async for item in get_raw_db().feedback.find({}):
        if item.get("response_id"):
            feedback_by_response[item["response_id"]] = item
    updates_by_feedback: dict[str, list[str]] = defaultdict(list)
    async for update in get_raw_db().memory_updates.find({}):
        updates_by_feedback[str(update.get("feedback_id"))].append(f"{update.get('memory_key')}:{update.get('update_action')}")

    records = []
    for user_id, user in cohort.items():
        async for message in db.messages.find({"user_id": user_id, "role": "assistant"}):
            message_id = str(message["_id"])
            context = message.get("context_used") or []
            profile = message.get("context_profile") or {}
            feedback = feedback_by_response.get(message_id, {})
            records.append({
                "participant": _pseudonym(user_id),
                "age_band": _age_band(user.get("age")),
                "answer_id": hashlib.sha256(message_id.encode()).hexdigest()[:12],
                "created_at": message.get("created_at"),
                "domain": message.get("domain"),
                "risk_flag_count": len(message.get("risk_flags") or []),
                "model": message.get("model_version") or message.get("model"),
                "twin_version": message.get("twin_version"),
                "confidence_score": message.get("confidence_score"),
                "latency_ms": message.get("latency_ms"),
                "context_items": len(context),
                "context_keys": sorted({item.get("key", "") for item in context}),
                "context_sections": dict(Counter(item.get("section", "") for item in context)),
                "mean_context_score": round(sum(item.get("score", 0) for item in context) / len(context), 3) if context else None,
                "excluded_items": len(profile.get("excluded", [])),
                "conflicts_resolved": len(profile.get("conflicts", [])),
                "scorer": profile.get("scorer"),
                "rating": feedback.get("rating"),
                "gave_correction": bool(feedback.get("correction")),
                "twin_updates": updates_by_feedback.get(str(feedback.get("_id")), []),
            })
    return records


def _rate(records: list[dict[str, Any]]) -> dict[str, Any]:
    rated = [r for r in records if r["rating"]]
    helpful = sum(r["rating"] == "helpful" for r in rated)
    return {"answers": len(records), "rated": len(rated), "helpful_rate": round(helpful / len(rated), 3) if rated else None}


@router.get("/effectiveness")
async def personalization_effectiveness(current_user: Dict[str, Any] = Depends(researchers)):
    """Does the twin get more useful as it evolves? Aggregates over consenting users."""
    cohort = await _cohort()
    records = await _records(cohort)
    result: dict[str, Any] = {"cohort_size": len(cohort), "min_cohort": MIN_COHORT, "overall": _rate(records)}
    if len(cohort) < MIN_COHORT:
        result["breakdowns"] = None
        result["note"] = f"Breakdowns are hidden until at least {MIN_COHORT} users have opted in to research."
        return result

    def bucket(version: Any) -> str:
        if not isinstance(version, int):
            return "unknown"
        return "1-2" if version <= 2 else "3-5" if version <= 5 else "6-10" if version <= 10 else "11+"

    by_version: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_version[bucket(record["twin_version"])].append(record)
        by_domain[record["domain"] or "unknown"].append(record)
    actions = Counter(action.split(":")[1] for r in records for action in r["twin_updates"] if ":" in action)
    result["breakdowns"] = {
        "helpful_rate_by_twin_version": {k: _rate(v) for k, v in sorted(by_version.items())},
        "helpful_rate_by_domain": {k: _rate(v) for k, v in sorted(by_domain.items())},
        "atee_actions": dict(actions),
        "mean_context_items": round(sum(r["context_items"] for r in records) / len(records), 2) if records else None,
        "conflicts_resolved": sum(r["conflicts_resolved"] for r in records),
        "urgent_escalations": sum(r["risk_flag_count"] > 0 for r in records),
    }
    return result


@router.get("/export")
async def export_anonymized(format: Literal["json", "csv"] = Query(default="json"),
                            current_user: Dict[str, Any] = Depends(researchers)):
    cohort = await _cohort()
    if len(cohort) < MIN_COHORT:
        raise HTTPException(status_code=403, detail=f"Export needs at least {MIN_COHORT} consenting participants (currently {len(cohort)}).")
    records = await _records(cohort)
    await record_audit(current_user["user_id"], "research_export", None, {"participants": len(cohort), "records": len(records), "format": format})
    if format == "json":
        return {"participants": len(cohort), "records": records}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]) if records else ["participant"])
    writer.writeheader()
    for record in records:
        writer.writerow({k: ";".join(v) if isinstance(v, list) else v for k, v in record.items()})
    buffer.seek(0)
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=evotwin_research_export.csv"})


@router.get("/evaluation")
async def evaluation_summary(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Latest saved benchmark report (python -m app.scripts.run_evaluation)."""
    if not EVALUATION_REPORT_PATH.is_file():
        return {"status": "not_run", "report": None}
    try:
        report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "not_run", "report": None}
    return {"status": "completed", "report": report}


@router.get("/context-evaluation")
async def context_evaluation(current_user: Dict[str, Any] = Depends(researchers)):
    """Deterministic context-construction evaluation (ACCM vs. baselines)."""
    report = run()
    return {
        "configurations": [
            {"name": "rht_query_only", "description": "RHealthTwin-style CP from the current message only; no persistent twin."},
            {"name": "full_profile", "description": "Every stored twin item in the prompt, without selection."},
            {"name": "evohealthtwin", "description": "ACCM (discover, validate, rank, structure) + twin-aware RPE."},
        ],
        **report,
    }
