from datetime import datetime, timedelta
import logging
import time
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
from app.services.ai_gemini import GeminiAPIError, extract_twin_updates, generate_gemini_response
from app.services.atee import apply_understood_updates, classify_feedback, evolve_twin, learnable_statements
from app.services.concern_service import concerns_prompt, mark_asked, open_concerns
from app.services.audit import record_system_event
from app.services.memory_service import list_memories, run_vector_operation
from app.services.knowledge_retrieval import retrieve_guidelines
from app.services.rpe import build_responsible_prompt, closest_examples, detect_red_flags
from app.services.semantic import detect_topics
from app.services.understanding import parse_updates
from app.services.vector_service import is_indexable, vector_memory_service

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)

HIDDEN_MESSAGE_FIELDS = {"_id", "rpe_trace"}


def _object_id(value: str, detail: str = "Session not found") -> ObjectId:
    try:
        return ObjectId(value)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail=detail) from exc


def response_confidence(profile: Any, prompt: Any, live_model: bool) -> float:
    """Confidence that the answer is well supported (stored as responses.confidence_score).

    This measures support, not medical certainty: how much relevant twin
    context and guideline grounding the answer could draw on.
      0.40 base
    + 0.25 x min(1, relevant twin items / 3)
    + 0.15 if guideline grounding was provided
    + 0.20 if a live model answered (the offline guide is template-based)
    Answers to urgent warning signs are capped at 0.40, because the right
    action is professional care rather than the assistant's advice.
    """
    support = min(1.0, len(profile.selected) / 3)
    score = 0.40 + 0.25 * support + (0.15 if prompt.grounding else 0.0) + (0.20 if live_model else 0.0)
    if prompt.slots.risk_flags:
        score = min(score, 0.40)
    return round(min(1.0, score), 2)


async def _semantic_hits(user_id: str, query: str, memories: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
    """FR7: embedding similarity between the query and the user's memories in ChromaDB.

    Returns None when semantic retrieval is off or unavailable, so the ACCM
    falls back to lexical/topic relevance.
    """
    if get_settings().semantic_backend.lower() != "chroma":
        return None
    hits = await run_vector_operation(vector_memory_service.semantic_search, user_id, query, 100) or []
    # Facts understood from free text are matched by what they mean and when they matter. Private
    # and health details and notes for today are not in ChromaDB, so their similarity is computed in memory.
    facts = [memory for memory in memories if memory.get("understood") or not is_indexable(memory)]
    texts = [f"{memory['content']}. {memory.get('relevant_when') or ''}".strip() for memory in facts]
    scores = await run_vector_operation(vector_memory_service.similarities, query, texts) or []
    hits = [*hits, *({"memory_id": memory["id"], "semantic_similarity": score} for memory, score in zip(facts, scores))]
    return hits or None


async def learn_from_message(db: Any, user_id: str, message: str, response: dict[str, Any], message_id: str,
                             following: tuple[str, ...] = ()) -> Optional[dict[str, Any]]:
    """ATEE: learn what the user revealed about themselves in this message.

    The model reports it, in its own words, in the same reply as the answer. The rules are
    used only when there is no such report (offline demo mode).
    """
    updates = parse_updates(response.get("twin_updates"), message, following)
    if updates is not None:
        if not updates:
            return None
        return await apply_understood_updates(db, user_id, updates, "neutral", f"message:{message_id}", None, "chat_message",
                                              advice="; ".join(response.get("recommendations") or []))
    statements = learnable_statements(message)
    if not statements:
        return None
    return await process_user_statement(db, user_id, statements, "neutral", f"message:{message_id}", None, source="chat_message")


async def process_user_statement(db: Any, user_id: str, correction: str, rating: str, feedback_id: str,
                                 rated_message: Optional[dict[str, Any]], source: str = "chat_feedback") -> dict[str, Any]:
    """Route a user statement through the ATEE.

    Sensitive or persistent profile changes become pending changes the user
    must confirm; everything else evolves the twin directly.
    """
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
            "source": source,
            "confidence": proposed.get("confidence", 0.8),
            "created_at": datetime.utcnow(),
            "confirmation_required": True,
            "confirmation_received": False,
        }
        inserted = await db.twin_history.insert_one(event)
        return {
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
        # No new facts to learn, but the rating still reinforces or weakens the
        # memories the rated answer relied on (ATEE step 8.6).
        result = await evolve_twin(db, user_id, rating, "", feedback_id, rated_message)
        return {
            **result,
            "classification": "general_feedback",
            "applied_changes": [],
            "pending_change": None,
            "memory_type": None,
        }

    result = await evolve_twin(db, user_id, rating, correction, feedback_id, rated_message)
    result["classification"] = classification["classification"]
    # A recurring temporary state becomes a pattern proposal the user must confirm.
    result["pending_change"] = result.get("pattern_proposal")
    result["clarification_required"] = classification.get("clarification_required")
    if classification["classification"] == "temporary_circumstance":
        result["memory_type"] = "session"
    return result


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

    started = time.perf_counter()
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

    long_term = await list_memories(user_id, "long_term")
    session_notes = await list_memories(user_id, "session")
    # 2. ACCM: discover, validate, rank and structure the relevant context.
    profile = construct_context(
        payload.content,
        user,
        latest_log,
        long_term,
        session_notes,
        conversation,
        semantic_hits=await _semantic_hits(user_id, payload.content, [*long_term, *session_notes]),
        user_id=user_id,
    )
    # 3. RPE: build the responsible system instruction and user prompt.
    urgent = bool(detect_red_flags(payload.content)) and "self-harm" not in detect_red_flags(payload.content)
    grounding = await run_vector_operation(retrieve_guidelines, payload.content, detect_topics(payload.content), urgent)
    concerns = await open_concerns(db, user)
    examples = await run_vector_operation(closest_examples, payload.content, vector_memory_service.similarities) \
        if get_settings().semantic_backend.lower() == "chroma" else None
    prompt = build_responsible_prompt(payload.content, profile, grounding, concerns_prompt(concerns), examples)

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
            await record_system_event("error", "gemini", str(exc), {"model": settings.gemini_model})
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # ACCM, last step of ranking: what the model judged relevant to this question.
    profile.apply_selection(response.get("context_selection"))
    if response.get("domain") and not prompt.slots.risk_flags:
        prompt.slots.domain = response["domain"]
    context_used = profile.context_used()
    context_summary = profile.summary()
    confidence = response_confidence(profile, prompt, live_model=not settings.demo_mode)
    latency_ms = round((time.perf_counter() - started) * 1000)
    twin = await db.digital_twins.find_one({"user_id": user_id})
    twin_version = (twin or {}).get("version", 1)
    # Messages are ordered by time, which MongoDB stores in milliseconds. Each one must be strictly later than the
    # one before; with equal times a question could follow its own answer in the history and be answered again.
    step = timedelta(milliseconds=1)
    now = datetime.utcnow()
    if conversation and conversation[-1]["created_at"]:
        now = max(now, conversation[-1]["created_at"] + step)
    await db.messages.insert_one({
        "user_id": user_id, "session_id": session_id, "role": "user", "content": payload.content,
        "created_at": now, "evidence": [],
    })
    assistant_created_at = max(datetime.utcnow(), now + step)
    assistant_result = await db.messages.insert_one({
        "user_id": user_id, "session_id": session_id, "role": "assistant", "content": response["response_text"],
        "created_at": assistant_created_at, "evidence": response["evidence_sources"], "context_used": context_used,
        "context_profile": context_summary, "prompt_slots": prompt.public_slots(), "rpe_trace": prompt.trace(),
        "model": "demo" if settings.demo_mode else settings.gemini_model,
        "model_version": response.get("model_version"),  # the model Google actually served
        "confidence_score": confidence, "latency_ms": latency_ms, "twin_version": twin_version,
        "domain": prompt.slots.domain, "risk_flags": prompt.slots.risk_flags,
    })
    message_id = str(assistant_result.inserted_id)
    await db.context_profiles.insert_one({
        "user_id": user_id, "session_id": session_id, "message_id": message_id, "query": payload.content,
        **context_summary, "created_at": assistant_created_at,
    })
    await db.chat_sessions.update_one({"_id": session_object_id, "user_id": user_id}, {"$set": {"updated_at": datetime.utcnow()}})

    if not prompt.slots.risk_flags and not settings.demo_mode:
        await mark_asked(db, concerns)
    # 5. ATEE: learn from this message. Nothing is stored from a message about self-harm.
    memory_evolution = None
    if "self-harm" not in prompt.slots.risk_flags:
        memory_evolution = await learn_from_message(db, user_id, payload.content, response, message_id,
                                                    tuple(concern["name"] for concern in concerns))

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
        confidence_score=confidence,
        memory_evolution=memory_evolution,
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
        "domain": (rated_message or {}).get("domain"),
        "twin_version": (rated_message or {}).get("twin_version"),
        "created_at": datetime.utcnow(),
    })

    updates = None
    if correction and not get_settings().demo_mode and "self-harm" not in detect_red_flags(correction):
        saved = [f"{item.get('label')}: {item.get('value')}" for item in (rated_message or {}).get("context_used") or []]
        user = await db.users.find_one({"_id": _object_id(user_id, "User not found")}) or {}
        following = [concern["name"] for concern in await open_concerns(db, user)] if user else []
        saved += [f"Problem mentioned recently: {name}" for name in following]
        try:
            updates = parse_updates(await extract_twin_updates(correction, saved), correction, following)
        except GeminiAPIError as exc:
            logger.warning("Feedback could not be read by the model, using rules: %s", exc)
    if updates is not None:
        result = await apply_understood_updates(db, user_id, updates, payload.rating, str(feedback.inserted_id), rated_message,
                                                "chat_feedback", correction)
    else:
        result = await process_user_statement(db, user_id, correction, payload.rating, str(feedback.inserted_id), rated_message)
    return {"status": "recorded", "feedback_id": str(feedback.inserted_id), **result}
