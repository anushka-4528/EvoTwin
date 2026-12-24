from datetime import datetime
import logging
from typing import Any, Dict, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.connection import get_db
from app.schemas.chat import ChatFeedbackCreate, ChatMessageCreate, ChatResponse, ChatSessionCreate, ChatSessionOut
from app.services.accm import construct_context
from app.services.ai_demo import demo_chat_response
from app.services.ai_gemini import GeminiAPIError, generate_gemini_response
from app.services.atee import classify_feedback, evolve_twin
from app.services.memory_service import list_memories
from app.services.rpe import build_responsible_prompt
from app.services.semantic import ChromaSemanticScorer

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)

HIDDEN_MESSAGE_FIELDS = {"_id", "rpe_trace"}


def _object_id(value: str, detail: str = "Session not found") -> ObjectId:
    try:
        return ObjectId(value)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail=detail) from exc


def _semantic_scorer() -> Optional[ChromaSemanticScorer]:
    settings = get_settings()
    if settings.semantic_backend.lower() == "chroma":
        return ChromaSemanticScorer(settings.chroma_persist_directory)
    return None


@router.get("/sessions", response_model=list[ChatSessionOut])
async def list_sessions(current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    result = []
    async for session in db.chat_sessions.find({"user_id": current_user["user_id"]}).sort("updated_at", -1):
        session["id"] = str(session["_id"])
        result.append(ChatSessionOut(**session))
    return result


@router.post("/sessions", response_model=ChatSessionOut)
async def create_session(payload: ChatSessionCreate, current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    session = {
        "user_id": current_user["user_id"],
        "title": payload.title or "New conversation",
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
    }
    result = await db.chat_sessions.insert_one(session)
    session["id"] = str(result.inserted_id)
    return ChatSessionOut(**session)


@router.get("/sessions/{session_id}")
async def get_session(session_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    session_doc = await db.chat_sessions.find_one({"_id": _object_id(session_id), "user_id": current_user["user_id"]})
    if not session_doc:
        raise HTTPException(status_code=404, detail="Session not found")
    session = {"id": str(session_doc["_id"]), **{key: value for key, value in session_doc.items() if key != "_id"}}
    messages = []
    async for msg in db.messages.find({"session_id": session_id, "user_id": current_user["user_id"]}).sort("created_at", 1):
        messages.append({"id": str(msg["_id"]), **{key: value for key, value in msg.items() if key not in HIDDEN_MESSAGE_FIELDS}})
    return {"session": session, "messages": messages}


@router.get("/messages/{message_id}/trace")
async def get_message_trace(message_id: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    """Full audit trail for one answer: ACCM selection and the exact RPE prompt."""
    db = get_db()
    message = await db.messages.find_one({"_id": _object_id(message_id, "Message not found"), "user_id": current_user["user_id"]})
    if not message or message.get("role") != "assistant":
        raise HTTPException(status_code=404, detail="Message not found")
    return {"message_id": message_id, "context_profile": message.get("context_profile"), "rpe": message.get("rpe_trace")}


@router.post("/sessions/{session_id}/messages", response_model=ChatResponse)
async def send_message(session_id: str, payload: ChatMessageCreate, current_user: Dict[str, Any] = Depends(get_current_user)):
    db = get_db()
    user_id = current_user["user_id"]
    session_object_id = _object_id(session_id)
    session = await db.chat_sessions.find_one({"_id": session_object_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    user = await db.users.find_one({"_id": _object_id(user_id, "User not found")})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # 1. Load the hierarchical digital twin.
    latest_log = None
    async for log in db.health_logs.find({"user_id": user_id}).sort("date", -1):
        latest_log = log
        break
    conversation: list[dict[str, Any]] = []
    async for message in db.messages.find({"session_id": session_id, "user_id": user_id}).sort("created_at", -1):
        if message.get("role") in {"user", "assistant"}:
            conversation.append({"role": message["role"], "content": message.get("content", "")[:2000],
                                 "created_at": message.get("created_at")})
        if len(conversation) == 8:
            break
    conversation.reverse()

    # 2. ACCM: discover, validate, rank and structure the relevant context.
    profile = construct_context(
        payload.content,
        user,
        latest_log,
        await list_memories(user_id, "long_term"),
        await list_memories(user_id, "session"),
        conversation,
        semantic_scorer=_semantic_scorer(),
        user_id=user_id,
    )
    # 3. RPE: build the responsible system instruction and user prompt.
    prompt = build_responsible_prompt(payload.content, profile)

    # 4. Generate the answer.
    settings = get_settings()
    if settings.demo_mode:
        response = demo_chat_response(prompt, profile)
    else:
        try:
            history = [{"role": turn["role"], "content": turn["content"]} for turn in conversation]
            response = await generate_gemini_response(prompt, history)
        except GeminiAPIError as exc:
            logger.warning("Gemini chat request failed: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    context_used = profile.context_used()
    context_summary = profile.summary()
    now = datetime.utcnow()
    await db.messages.insert_one({
        "user_id": user_id, "session_id": session_id, "role": "user", "content": payload.content,
        "created_at": now, "evidence": [],
    })
    assistant_created_at = datetime.utcnow()
    assistant_result = await db.messages.insert_one({
        "user_id": user_id, "session_id": session_id, "role": "assistant", "content": response["response_text"],
        "created_at": assistant_created_at, "evidence": response["evidence_sources"], "context_used": context_used,
        "context_profile": context_summary, "prompt_slots": prompt.public_slots(), "rpe_trace": prompt.trace(),
        "model": "demo" if settings.demo_mode else settings.gemini_model,
    })
    message_id = str(assistant_result.inserted_id)
    await db.context_profiles.insert_one({
        "user_id": user_id, "session_id": session_id, "message_id": message_id, "query": payload.content,
        **context_summary, "created_at": assistant_created_at,
    })
    await db.chat_sessions.update_one({"_id": session_object_id, "user_id": user_id}, {"$set": {"updated_at": datetime.utcnow()}})

    return ChatResponse(
        message={"id": message_id, "role": "assistant", "content": response["response_text"], "created_at": assistant_created_at,
                 "evidence": response["evidence_sources"], "context_used": context_used},
        response_text=response["response_text"],
        personalized_observations=response["personalized_observations"],
        recommendations=response["recommendations"],
        rationale=response["rationale"],
        evidence_sources=response["evidence_sources"],
        uncertainty=response["uncertainty"],
        safety_notice=response["safety_notice"],
        follow_up_question=response.get("follow_up_question"),
        context_used=context_used,
        context_profile=context_summary,
        prompt_slots=prompt.public_slots(),
    )


@router.post("/sessions/{session_id}/feedback")
async def submit_feedback(
    session_id: str,
    payload: ChatFeedbackCreate,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    db = get_db()
    user_id = current_user["user_id"]
    session = await db.chat_sessions.find_one({"_id": _object_id(session_id), "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    rated_message = None
    if payload.message_id:
        rated_message = await db.messages.find_one({"_id": _object_id(payload.message_id, "Message not found"), "user_id": user_id})
        if not rated_message or rated_message.get("session_id") != session_id:
            raise HTTPException(status_code=404, detail="Message not found")
    else:
        async for message in db.messages.find({"session_id": session_id, "user_id": user_id}).sort("created_at", -1):
            if message.get("role") == "assistant":
                rated_message = message
                break

    correction = (payload.correction or "").strip()
    feedback = await db.feedback.insert_one({
        "user_id": user_id,
        "session_id": session_id,
        "response_id": str(rated_message["_id"]) if rated_message else None,
        "rating": payload.rating,
        "correction": correction or None,
        "created_at": datetime.utcnow(),
    })

    classification = classify_feedback(correction)
    proposed = classification.get("pending_change")
    if not proposed and classification.get("activity_changes"):
        user = await db.users.find_one({"_id": _object_id(user_id, "User not found")})
        for change in classification["activity_changes"]:
            opposite = "avoided_activities" if change["category"] == "preferred_activities" else "preferred_activities"
            if any(str(value).casefold() == change["activity"].casefold() for value in (user or {}).get(opposite, [])):
                proposed = {
                    "category": change["category"],
                    "operation": "add",
                    "value": change["activity"],
                    "reason": "The proposed activity preference conflicts with an existing profile preference.",
                    "confidence": 0.8,
                }
                classification["classification"] = "contradiction"
                break

    if proposed:
        operation = proposed.get("operation", proposed.get("action", "add"))
        event = {
            "user_id": user_id,
            "event_type": "evolution_proposed",
            "status": "pending",
            "category": proposed["category"],
            "operation": operation,
            "new_value": proposed["value"],
            "reason": proposed.get("reason", "A sensitive or persistent profile change requires confirmation."),
            "source": "chat_feedback",
            "confidence": proposed.get("confidence", 0.8),
            "created_at": datetime.utcnow(),
            "confirmation_required": True,
            "confirmation_received": False,
        }
        inserted = await db.twin_history.insert_one(event)
        return {
            "status": "recorded",
            "feedback_id": str(feedback.inserted_id),
            "classification": classification["classification"],
            "applied_changes": [],
            "pending_change": {
                "id": str(inserted.inserted_id),
                "category": proposed["category"],
                "value": proposed["value"],
            },
            "memory_type": None,
            "clarification_required": classification.get("clarification_required"),
        }

    if classification["classification"] == "general_feedback":
        await db.twin_history.insert_one({
            "user_id": user_id,
            "event_type": "response_feedback",
            "summary": f"Assistant response marked {payload.rating.replace('_', ' ')}.",
            "created_at": datetime.utcnow(),
        })
        return {
            "status": "recorded",
            "feedback_id": str(feedback.inserted_id),
            "classification": "general_feedback",
            "applied_changes": [],
            "pending_change": None,
            "memory_type": None,
        }

    result = await evolve_twin(db, user_id, payload.rating, correction, str(feedback.inserted_id), rated_message)
    result["classification"] = classification["classification"]
    result["pending_change"] = None
    result["clarification_required"] = classification.get("clarification_required")
    if classification["classification"] == "temporary_circumstance":
        result["memory_type"] = "session"
    return {"status": "recorded", "feedback_id": str(feedback.inserted_id), **result}
