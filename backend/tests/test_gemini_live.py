import os

import pytest

from app.core.config import get_settings
from app.services.accm import construct_context
from app.services.ai_gemini import generate_gemini_response
from app.services.rpe import build_responsible_prompt


@pytest.mark.asyncio
async def test_live_gemini_returns_valid_evo_twin_response(monkeypatch):
    """One real Gemini request using synthetic, non-personal test content."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        pytest.skip("GEMINI_API_KEY is not configured.")

    settings = get_settings()
    monkeypatch.setattr(settings, "gemini_api_key", api_key)
    monkeypatch.setattr(settings, "gemini_model", os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))

    query = "Suggest one simple, low-risk way to add more movement to a desk-based day."
    profile = construct_context(query, {"preferred_activities": ["Walking"]})
    prompt = build_responsible_prompt(query, profile)
    result = await generate_gemini_response(prompt, [{"role": "user", "content": query}])

    assert isinstance(result.get("response_text"), str) and result["response_text"].strip()
    assert isinstance(result.get("recommendations"), list)
    assert isinstance(result.get("rationale"), str) and result["rationale"].strip()
    assert result.get("safety_notice")
