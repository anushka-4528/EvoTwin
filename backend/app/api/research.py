from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.core.security import get_current_user
from app.evaluation.context_eval import run

router = APIRouter(prefix="/research", tags=["research"])


@router.get("/evaluation")
async def evaluation_summary(current_user: Dict[str, Any] = Depends(get_current_user)):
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
