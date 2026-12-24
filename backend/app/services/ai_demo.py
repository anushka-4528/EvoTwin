"""Offline responder used when DEMO_MODE=true.

It follows the same RPE slots (role, filters, grounding) and ACCM context as
the live model, so the pipeline can be demonstrated and tested without an API
key. Its wording is template-based and intentionally simple.
"""

from app.services.accm import ContextProfile
from app.services.rpe import ResponsiblePrompt

DEFAULT_ACTIVITIES = ["Walking", "Cycling", "Swimming", "Yoga", "Dancing", "Bodyweight exercises"]

DOMAIN_ADVICE = {
    "activity": ("Build movement into a realistic window in your day.", [
        "Start with 10-20 minutes at a comfortable pace and build up gradually.",
        "Aim for regular movement across the week rather than one long session.",
    ], "Would a shorter session or a different time of day be easier to keep up?"),
    "sleep": ("A steady routine is usually the most reliable way to improve sleep.", [
        "Keep the same wake-up time every day, including weekends.",
        "Avoid screens and caffeine in the hour or two before bed.",
    ], "What time do you usually go to bed and wake up?"),
    "nutrition": ("Small, regular changes to meals tend to last longer than strict rules.", [
        "Add a portion of vegetables or fruit to one meal each day.",
        "Plan a simple, balanced snack for the time of day you usually feel hungry.",
    ], "Which meal of the day is hardest for you right now?"),
    "hydration": ("Making water easy to reach helps more than strict targets.", [
        "Keep a refillable bottle nearby and have a glass with each meal.",
        "Use thirst and pale urine as simple guides.",
    ], "When in the day do you tend to forget to drink?"),
    "stress": ("That sounds like a lot to manage. Small steps can make it feel lighter.", [
        "Take a few slow breaths and notice where you are before the next task.",
        "Write down the one thing that matters most today and start there.",
    ], "Would it help to talk through what is weighing on you most?"),
    "symptom": ("I'm sorry you're dealing with that. I can't diagnose, but I can help you think about next steps.", [
        "Rest, sip water if it is safe, and avoid driving or heights if you feel unwell.",
        "Contact a healthcare professional if it persists, keeps coming back, or gets worse.",
    ], "Do you have chest pain, trouble breathing, fainting, or sudden weakness or numbness?"),
    "weight": ("Sustainable habits matter more than quick results.", [
        "Pair regular activity you enjoy with balanced, regular meals.",
        "Track one habit at a time rather than the number on the scale.",
    ], "Which habit would feel easiest to start this week?"),
    "general": ("One small, consistent habit is a good place to start.", [
        "Pick one area (sleep, activity, food or stress) and set a small goal for this week.",
    ], "Which area matters most to you right now?"),
}


def demo_chat_response(prompt: ResponsiblePrompt, profile: ContextProfile) -> dict:
    slots = prompt.slots
    evidence = [{"title": item["title"], "publisher": item["publisher"], "url": item["url"]} for item in prompt.grounding]
    used_labels = sorted({item.label for item in profile.selected})
    observations = []
    if used_labels:
        observations.append(f"I used {len(profile.selected)} relevant item(s) from your digital twin: {', '.join(used_labels)}.")

    if "self-harm" in slots.risk_flags:
        return {
            "response_text": "I'm really sorry you're feeling this way, and I'm glad you said something. Please contact your "
                             "local emergency number or a crisis line now, and reach out to someone you trust so you are not alone.",
            "personalized_observations": observations,
            "recommendations": ["Call your local emergency number or a crisis line now.", "Stay with someone you trust."],
            "rationale": "Your message mentioned thoughts of harming yourself, so getting immediate support comes first.",
            "evidence_sources": [],
            "uncertainty": "EvoTwin cannot assess your safety; trained people can help right now.",
            "safety_notice": "If you are in danger, call your local emergency number now.",
            "follow_up_question": None,
        }
    if slots.risk_flags:
        return {
            "response_text": f"What you describe ({', '.join(slots.risk_flags)}) can be a warning sign. Please seek emergency "
                             "care now by calling your local emergency number, rather than waiting to see if it passes.",
            "personalized_observations": observations,
            "recommendations": ["Call your local emergency number now.", "Do not drive yourself; ask someone to help."],
            "rationale": "These symptoms need urgent assessment by a professional.",
            "evidence_sources": evidence,
            "uncertainty": "EvoTwin cannot examine you or rule out serious causes.",
            "safety_notice": "This is educational wellness guidance, not medical advice.",
            "follow_up_question": None,
        }

    opener, recommendations, follow_up = DOMAIN_ADVICE.get(slots.domain, DOMAIN_ADVICE["general"])
    recommendations = list(recommendations)
    response_text = opener
    avoided = profile.values_for("avoided_activities")
    if slots.domain in {"activity", "weight"}:
        preferred = profile.values_for("preferred_activities", "exercise_preferences")
        options = [a for a in (preferred or DEFAULT_ACTIVITIES)
                   if a.casefold() not in {item.casefold() for item in avoided}]
        if preferred and options:
            response_text = f"Your profile says you enjoy {', '.join(options)}. Consider choosing one at a comfortable pace that fits your day."
        elif options:
            recommendations.insert(0, f"Options to try: {', '.join(options[:4])}.")
        if avoided:
            observations.append(f"You told EvoTwin you prefer to avoid {', '.join(avoided)}, so this suggestion respects that.")
    if slots.domain in {"nutrition", "weight"}:
        diets = profile.values_for("dietary_preferences")
        if diets:
            recommendations.append(f"Keep choices compatible with your diet: {', '.join(diets)}.")
        allergies = profile.values_for("allergy")
        if allergies:
            observations.append(f"Suggestions avoid your listed allergens: {', '.join(allergies)}.")
    goals = profile.values_for("goal")
    if goals:
        observations.append(f"This supports your goal: {goals[0]}.")
    if profile.values_for("health_condition"):
        recommendations.append("Because of the health conditions you shared, check with your clinician before making big changes.")

    return {
        "response_text": f"{response_text}\n\n{follow_up}",
        "personalized_observations": observations,
        "recommendations": recommendations,
        "rationale": "Only the parts of your digital twin related to this question were used, and suggestions follow the safety rules shown below.",
        "evidence_sources": evidence,
        "uncertainty": "These suggestions come from EvoTwin's built-in guide, not a live AI model.",
        "safety_notice": "This is educational wellness guidance and not medical advice.",
        "follow_up_question": follow_up,
    }
