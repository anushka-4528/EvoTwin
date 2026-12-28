import re
from datetime import datetime
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any, Dict

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.security import get_current_user
from app.database.connection import get_db
from app.schemas.report import ReportCandidateConfirmation
from app.services.memory_service import create_memory

router = APIRouter(prefix="/reports", tags=["reports"])


async def _require_health_consent(user_id: str) -> None:
    user = await get_db().users.find_one({"_id": ObjectId(user_id)})
    if str((user or {}).get("health_consent") or "").strip().casefold() == "no":
        raise HTTPException(status_code=403, detail="Turn on sharing of health details in Settings to add a health report.")


MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_CANDIDATES = 50
MAX_EXCERPT_LENGTH = 500
MAX_EXTRACTED_TEXT_LENGTH = 50_000
RELEVANT_TERMS = {
    "allergy": re.compile(r"\ballerg(?:y|ies)\b", re.IGNORECASE),
    "medication": re.compile(r"\b(?:medication|prescription|medicine|drug)\b", re.IGNORECASE),
    "measurement": re.compile(r"\b(?:blood pressure|heart rate|glucose|cholesterol|lab result|test result)\b", re.IGNORECASE),
    "condition": re.compile(r"\b(?:diagnos(?:is|ed)|condition|medical history)\b", re.IGNORECASE),
}


def extract_report_candidates(text: str) -> list[dict[str, Any]]:
    excerpts: list[str] = []
    for line in re.split(r"[\r\n]+|(?<=[.!?])\s+", text):
        normalized = re.sub(r"\s+", " ", line).strip()
        if normalized and normalized not in excerpts:
            excerpts.append(normalized[:MAX_EXCERPT_LENGTH])

    candidates = []
    for excerpt in excerpts:
        category = next(
            (name for name, pattern in RELEVANT_TERMS.items() if pattern.search(excerpt)),
            "unclassified_excerpt",
        )
        candidates.append({
            "category": category,
            "excerpt": excerpt,
            "confirmed": False,
        })
        if len(candidates) >= MAX_CANDIDATES:
            break
    return candidates


def _report_out(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(report["_id"]),
        "filename": report["filename"],
        "page_count": report["page_count"],
        "extracted_at": report["extracted_at"],
        "status": report["status"],
        "candidates": report["candidates"],
    }


@router.get("")
async def list_reports(current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    reports = []
    async for report in db.medical_reports.find({"user_id": current_user["user_id"]}).sort("extracted_at", -1):
        reports.append(_report_out(report))
    return reports


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_report(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await _require_health_consent(current_user["user_id"])
    try:
        filename = (file.filename or "").replace("\\", "/").split("/")[-1]
        if not filename.lower().endswith(".pdf") or file.content_type != "application/pdf":
            raise HTTPException(status_code=415, detail="Upload a PDF medical report.")
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds the 5 MB upload limit.")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="The uploaded file is not a valid PDF.")

        try:
            reader = PdfReader(BytesIO(content), strict=False)
            if reader.is_encrypted:
                raise HTTPException(status_code=422, detail="Encrypted PDFs are not supported.")
            page_count = len(reader.pages)
            if page_count > MAX_PDF_PAGES:
                raise HTTPException(status_code=413, detail="PDF exceeds the 30 page processing limit.")
            text_parts = []
            total_length = 0
            for page in reader.pages:
                page_text = page.extract_text() or ""
                remaining = MAX_EXTRACTED_TEXT_LENGTH - total_length
                if remaining <= 0:
                    break
                text_parts.append(page_text[:remaining])
                total_length += min(len(page_text), remaining)
            text = "\n".join(text_parts)
        except PdfReadError as exc:
            raise HTTPException(status_code=422, detail="Unable to read this PDF.") from exc

        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail="No selectable text was found. Scanned PDFs require OCR and are not supported.",
            )
        candidates = extract_report_candidates(text)
        if not candidates:
            raise HTTPException(status_code=422, detail="No reviewable text was extracted.")

        report = {
            "user_id": current_user["user_id"],
            "filename": PurePosixPath(filename).name[:160],
            "page_count": page_count,
            "extracted_at": datetime.utcnow(),
            "status": "pending_review",
            "candidates": candidates,
            "original_file_stored": False,
        }
        db = get_db()
        result = await db.medical_reports.insert_one(report)
        report["_id"] = result.inserted_id
        return _report_out(report)
    finally:
        await file.close()


@router.post("/{report_id}/confirm")
async def confirm_report_candidate(
    report_id: str,
    payload: ReportCandidateConfirmation,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        object_id = ObjectId(report_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    db = get_db()
    report = await db.medical_reports.find_one({
        "_id": object_id,
        "user_id": current_user["user_id"],
    })
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    candidates = list(report["candidates"])
    if payload.candidate_index >= len(candidates):
        raise HTTPException(status_code=404, detail="Extracted item not found.")
    candidate = candidates[payload.candidate_index]
    if candidate.get("confirmed"):
        return {
            "status": "already_confirmed",
            "memory_id": candidate.get("memory_id"),
        }
    if candidate.get("rejected"):
        raise HTTPException(status_code=409, detail="This extracted item was already rejected.")
    await _require_health_consent(current_user["user_id"])

    record = await create_memory(current_user["user_id"], {
        "category": "medical_report_excerpt",
        "content": candidate["excerpt"],
        "memory_type": "long_term",
        "source": "confirmed_medical_report",
        "source_reference": str(report["_id"]),
        "confidence": 0.8,
        "importance": 0.8,
    })
    candidate["confirmed"] = True
    candidate["confirmed_at"] = datetime.utcnow()
    candidate["memory_id"] = record["id"]
    status_text = "reviewed" if all(item.get("confirmed") or item.get("rejected") for item in candidates) else "pending_review"
    await db.medical_reports.update_one(
        {"_id": object_id, "user_id": current_user["user_id"]},
        {"$set": {"candidates": candidates, "status": status_text}},
    )
    return {"status": "confirmed", "memory_id": record["id"]}


@router.post("/{report_id}/reject")
async def reject_report_candidate(
    report_id: str,
    payload: ReportCandidateConfirmation,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        object_id = ObjectId(report_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    db = get_db()
    report = await db.medical_reports.find_one({
        "_id": object_id,
        "user_id": current_user["user_id"],
    })
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    candidates = list(report["candidates"])
    if payload.candidate_index >= len(candidates):
        raise HTTPException(status_code=404, detail="Extracted item not found.")
    candidate = candidates[payload.candidate_index]
    if candidate.get("confirmed"):
        raise HTTPException(status_code=409, detail="A confirmed item cannot be rejected.")
    if candidate.get("rejected"):
        return {"status": "already_rejected"}

    candidate["rejected"] = True
    candidate["rejected_at"] = datetime.utcnow()
    status_text = "reviewed" if all(item.get("confirmed") or item.get("rejected") for item in candidates) else "pending_review"
    await db.medical_reports.update_one(
        {"_id": object_id, "user_id": current_user["user_id"]},
        {"$set": {"candidates": candidates, "status": status_text}},
    )
    return {"status": "rejected"}


@router.delete("/{report_id}")
async def delete_report(
    report_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        object_id = ObjectId(report_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    result = await get_db().medical_reports.delete_one({
        "_id": object_id,
        "user_id": current_user["user_id"],
    })
    if not result.deleted_count:
        raise HTTPException(status_code=404, detail="Report not found.")
    return {"status": "deleted"}
