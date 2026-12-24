import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.core.security import get_current_user

router = APIRouter(prefix="/research", tags=["research"])
EVALUATION_REPORT_PATH = Path(__file__).resolve().parents[2] / "data" / "evaluation_report.json"


@router.get("/evaluation")
async def evaluation_summary(current_user: Dict[str, Any] = Depends(get_current_user)):
    if not EVALUATION_REPORT_PATH.is_file():
        return {"status": "not_run", "report": None}
    try:
        report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "not_run", "report": None}
    return {"status": "completed", "report": report}
