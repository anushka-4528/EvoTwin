import asyncio
import json
import logging
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class GeminiConfigurationError(RuntimeError):
    pass


class GeminiUnavailableError(RuntimeError):
    pass


def validate_gemini_response(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise GeminiUnavailableError("Gemini returned an empty response")
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GeminiUnavailableError("Gemini returned an invalid response") from exc

    if not isinstance(payload, dict):
        raise GeminiUnavailableError("Gemini returned a response with an invalid structure")
    required = {
        "response_text",
        "personalized_observations",
        "recommendations",
        "rationale",
        "uncertainty",
        "safety_notice",
    }
    if not required.issubset(payload):
        raise GeminiUnavailableError("Gemini response is missing required fields")
    for field in ("response_text", "rationale", "uncertainty", "safety_notice"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise GeminiUnavailableError(f"Gemini field '{field}' is empty or invalid")
    if len(payload["response_text"]) > 7000:
        raise GeminiUnavailableError("Gemini response exceeds the allowed size")

    payload.setdefault("evidence_sources", [])
    payload.setdefault("follow_up_question", None)
    for field in ("personalized_observations", "recommendations", "evidence_sources"):
        if not isinstance(payload[field], list):
            raise GeminiUnavailableError(f"Gemini field '{field}' has an invalid type")
    if not all(isinstance(item, str) for item in payload["personalized_observations"] + payload["recommendations"]):
        raise GeminiUnavailableError("Gemini response lists contain invalid items")
    if not all(isinstance(item, dict) for item in payload["evidence_sources"]):
        raise GeminiUnavailableError("Gemini evidence sources contain invalid items")
    if payload["follow_up_question"] is not None and not isinstance(payload["follow_up_question"], str):
        raise GeminiUnavailableError("Gemini follow-up question has an invalid type")
    return payload


async def generate_gemini_response(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise GeminiConfigurationError("Gemini API key is not configured")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiUnavailableError("The official Google GenAI SDK is not installed") from exc

    client = genai.Client(api_key=settings.gemini_api_key)
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        max_output_tokens=1200,
    )
    try:
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=settings.gemini_model,
                contents=user_prompt,
                config=config,
            ),
            timeout=settings.gemini_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise GeminiUnavailableError("Gemini request timed out") from exc
    except Exception as exc:
        logger.warning("Gemini request failed: %s", type(exc).__name__)
        raise GeminiUnavailableError("Gemini is temporarily unavailable") from exc

    return validate_gemini_response(getattr(response, "text", "") or "")
