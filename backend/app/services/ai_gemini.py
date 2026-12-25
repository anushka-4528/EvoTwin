import json
import logging
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.services.rpe import ResponsiblePrompt

logger = logging.getLogger(__name__)


class GeminiAPIError(Exception):
    pass


class GeminiChatResult(BaseModel):
    response_text: str
    personalized_observations: list[str]
    recommendations: list[str]
    rationale: str
    uncertainty: str
    follow_up_question: str | None = None


def _extract_response(payload: dict[str, Any]) -> GeminiChatResult:
    try:
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        result = GeminiChatResult.model_validate_json(text)
    except (KeyError, IndexError, TypeError, ValidationError) as exc:
        raise GeminiAPIError("Gemini returned an unexpected response.") from exc
    except json.JSONDecodeError as exc:
        raise GeminiAPIError("Gemini returned invalid JSON.") from exc
    return result


def build_request_body(prompt: ResponsiblePrompt, conversation_history: list[dict[str, str]] | None = None,
                       extra_parts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The exact generateContent body the app sends (reused by the evaluation harness)."""
    return {
        "systemInstruction": {"parts": [{"text": prompt.system_instruction}]},
        "contents": [
            *[
                {
                    "role": "model" if turn["role"] == "assistant" else "user",
                    "parts": [{"text": turn["content"]}],
                }
                for turn in (conversation_history or [])
                if turn.get("role") in {"user", "assistant"} and turn.get("content")
            ],
            {"role": "user", "parts": [{"text": prompt.user_prompt}, *(extra_parts or [])]},
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }


def parse_gemini_payload(payload: dict[str, Any], prompt: ResponsiblePrompt) -> dict[str, Any]:
    """Turn a generateContent response into the app's answer structure."""
    result = _extract_response(payload)
    response_text = result.response_text.strip()
    follow_up_question = result.follow_up_question
    if follow_up_question and follow_up_question.casefold() not in response_text.casefold():
        response_text = f"{response_text}\n\n{follow_up_question.strip()}"
    return {
        "response_text": response_text,
        "personalized_observations": result.personalized_observations,
        "recommendations": result.recommendations,
        "rationale": result.rationale,
        "evidence_sources": [
            {"title": item["title"], "publisher": item["publisher"], "url": item["url"]} for item in prompt.grounding
        ],
        "uncertainty": result.uncertainty,
        "safety_notice": "This is educational wellness guidance, not medical advice.",
        "follow_up_question": follow_up_question,
        "model_version": payload.get("modelVersion"),
    }


async def generate_gemini_response(
    prompt: ResponsiblePrompt,
    conversation_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Send the RPE's system instruction and user prompt to Gemini."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise GeminiAPIError("Gemini is enabled, but GEMINI_API_KEY is not configured.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    request_body = build_request_body(prompt, conversation_history)

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                url,
                headers={"x-goog-api-key": settings.gemini_api_key},
                json=request_body,
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        logger.warning("Gemini returned HTTP %s.", exc.response.status_code)
        raise GeminiAPIError(f"Gemini request failed with HTTP {exc.response.status_code}.") from exc
    except httpx.RequestError as exc:
        logger.warning("Gemini request could not be completed: %s", type(exc).__name__)
        raise GeminiAPIError("Gemini could not be reached. Check your connection and try again.") from exc
    except json.JSONDecodeError as exc:
        raise GeminiAPIError("Gemini returned an invalid response.") from exc

    return parse_gemini_payload(payload, prompt)
