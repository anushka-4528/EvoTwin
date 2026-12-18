import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.core.security import get_current_user

router = APIRouter(prefix="/research", tags=["research"])
EVALUATION_REPORT_PATH = Path(__file__).resolve().parents[2] / "data" / "evaluation_report.json"


@router.get("/evaluation")
async def evaluation_summary(current_user: Dict[str, Any] = Depends(get_current_user)):
    report = None
    if EVALUATION_REPORT_PATH.is_file():
        report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    return {
        "configurations": [
            {"name": "Basic retrieval baseline", "description": "No Digital Twin memories are retrieved."},
            {"name": "Static-context baseline", "description": "The same active memory list is supplied for every query."},
            {"name": "EvoHealthTwin ACCM", "description": "Adaptive memory discovery, validation, ranking and structuring."},
        ],
        "status": "completed" if report is not None else "not_run",
        "report": report,
    }
