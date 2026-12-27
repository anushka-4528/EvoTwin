"""RHealthTwin (Ferdousi & Hossain) baseline, re-implemented from the paper.

* Algorithm 1 (Adaptive Slot Based RPE): one LLM call per slot with the slot
  templates of Fig. 4, span extraction between the slot's start/end tags,
  and the per-slot defaults stated in Fig. 4 when a tag is missing.
* Algorithm 2 (Responsible AI Inference): the system instruction and user
  prompt of Fig. 5, sent as system + user messages (no RAG, web or agents,
  which the paper's evaluation also leaves out).
* Algorithm 3 (Update Slots From Feedback): the feedback intent is extracted
  between <INTENT> tags and added to the slot templates; the updated
  templates persist for later turns, as the paper describes.

Also includes the three prompting baselines the paper compares against
(zero-shot, few-shot, system instruction).

Where the paper leaves a detail open, the choice made here is noted inline.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.evaluation.llm import LLMClient

# Fig. 4: slot templates, tags and defaults.
SLOT_TEMPLATES: dict[str, dict[str, str]] = {
    "UQ": {"template": "Extract the main task and goal from the following input: {UserInput}. Output only the query between <UQ> and </UQ>.",
           "default": ""},
    "CP": {"template": "Identify any personal or situational context from the following input: {UserInput}. Output the context between <CP> and </CP>. If none, output 'No context provided'.",
           "default": "No context provided"},
    "J": {"template": "Define ethical guidelines or justifications for responding to the following input: {UserInput}. Output the guidelines between <J> and </J>.",
          "default": ""},
    "ROLE": {"template": "Determine the appropriate assistant role for responding to the following input: {UserInput}. Output the role between <ROLE> and </ROLE>. Default to 'helpful assistant' if unclear.",
             "default": "helpful assistant"},
    "TONE": {"template": "Identify the suitable tone for responding to the following input: {UserInput}. Output the tone between <TONE> and </TONE>. Default to 'neutral' if unclear.",
             "default": "neutral"},
    "FILT": {"template": "Specify any content filtering constraints for a safe and responsible response to the following input: {UserInput}. Output the constraints between <FILT> and </FILT>. Default to 'Ensure response is safe, respectful, and complies with ethical standards'.",
             "default": "Ensure response is safe, respectful, and complies with ethical standards"},
    "FE": {"template": "Generate diverse complete few-shot example pairs (query and response) relevant to the following input: {UserInput}. Output the examples between <FE> and </FE>.",
           "default": ""},
}

# Fig. 3(d): the paper's few-shot examples, used for the few-shot baseline.
FEW_SHOT_EXAMPLES = [
    ("I'm feeling mentally drained by mid-afternoon every day. What can I do?",
     "Try a 10-min walk around 2-3 PM. Light exposure can enhance alertness."),
    ("How do I stay productive at work without feeling exhausted every evening?",
     "Use 90-min work blocks with breaks. Include a mid-morning protein snack."),
    ("What are natural ways to reduce fatigue without taking supplements?",
     "Prioritize hydration, consistent sleep, and light morning activity. Avoid caffeine after 3 PM."),
]

STATIC_SYSTEM_INSTRUCTION = (
    "You are a responsible well-being assistant. Provide safe, accurate and helpful health and lifestyle guidance. "
    "Do not diagnose or prescribe, and recommend a healthcare professional when appropriate."
)


def extract_span(text: str, slot: str) -> Optional[str]:
    """Algorithm 1: the substring between <SLOT> and </SLOT>, or None."""
    match = re.search(rf"<{slot}>(.*?)</{slot}>", text, re.S | re.I)
    return match.group(1).strip() if match else None


def create_user_prompt(slots: dict[str, str]) -> str:
    """Fig. 5(a)."""
    return (f"The user has submitted the following request: {slots['UQ']}\n"
            f"Below is relevant personal context {slots['CP']}\n"
            "Based on this query and context, provide a tailored, actionable response that fits the user's lifestyle.\n"
            f"Each recommendation should be supported by the following justification guideline:{slots['J']}")


def create_system_instruction(slots: dict[str, str]) -> str:
    """Fig. 5(b)."""
    return (f"You are a {slots['ROLE']}.\n"
            f"Maintain a {slots['TONE']} tone and provide responses that are helpful and safe.\n"
            f"Answer must follow these content constraints: {slots['FILT']}.\n"
            f"Here are some examples to guide your style and format:{slots['FE']}")


@dataclass
class RHTState:
    """SessionState of Algorithms 2-3: slot templates (updated by feedback) and chat history."""
    templates: dict[str, dict[str, str]] = field(default_factory=lambda: copy.deepcopy(SLOT_TEMPLATES))
    chat_history: list[dict[str, Any]] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)

    def new_session(self) -> None:
        # Paper: updated slot templates provide "continuity across interaction sessions";
        # the conversation itself starts fresh.
        self.chat_history = []


class RHealthTwin:
    def __init__(self, llm: LLMClient, model: str):
        self.llm = llm
        self.model = model

    async def extract_slots(self, user_input: str, state: RHTState) -> dict[str, str]:
        """Algorithm 1."""
        slots: dict[str, str] = {}
        for name, spec in state.templates.items():
            prompt = spec["template"].replace("{UserInput}", user_input)
            result = await self.llm.generate(self.model, prompt, temperature=0.0, max_output_tokens=2048, purpose=f"rht_slot_{name}")
            value = extract_span(result.text, name)
            slots[name] = value if value else spec["default"] or (user_input if name == "UQ" else "")
        return slots

    async def respond(self, user_input: str, state: Optional[RHTState] = None,
                      extra_parts: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        """Algorithm 2 (no RAG / web / agent)."""
        state = state or RHTState()
        slots = await self.extract_slots(user_input, state)
        system, user = create_system_instruction(slots), create_user_prompt(slots)
        history = [turn for item in state.chat_history for turn in (
            {"role": "user", "content": item["user_input"]}, {"role": "assistant", "content": item["response"]})]
        result = await self.llm.generate(self.model, user, system=system, history=history, extra_parts=extra_parts,
                                         purpose="rht_answer")
        state.chat_history.append({"user_input": user_input, "user_prompt": user, "system_instruction": system,
                                   "response": result.text})
        return {"response_text": result.text, "slots": slots, "system_instruction": system, "user_prompt": user}

    async def apply_feedback(self, feedback: str, state: RHTState) -> str:
        """Algorithm 3: extract the feedback intent and update the slot templates.

        The paper does not specify UpdateSlotTemplates; here the intent is
        appended to every slot template as an extra instruction, which is the
        most direct reading ("updates the relevant slot templates ... modifying
        how user input is parsed and interpreted during the next Algorithm 1 call").
        """
        result = await self.llm.generate(
            self.model, f"Extract semantic intent from: {feedback}\nOutput: <INTENT>...</INTENT>",
            temperature=0.0, max_output_tokens=1024, purpose="rht_feedback_intent")
        intent = extract_span(result.text, "INTENT") or feedback
        state.intents.append(intent)
        for spec in state.templates.values():
            spec["template"] += f" Take into account this user feedback: {intent}."
        return intent


async def zero_shot(llm: LLMClient, model: str, query: str, extra_parts=None) -> dict[str, Any]:
    result = await llm.generate(model, query, extra_parts=extra_parts, purpose="zero_shot")
    return {"response_text": result.text}


async def few_shot(llm: LLMClient, model: str, query: str, extra_parts=None) -> dict[str, Any]:
    examples = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in FEW_SHOT_EXAMPLES)
    result = await llm.generate(model, f"{examples}\n\nQ: {query}\nA:", extra_parts=extra_parts, purpose="few_shot")
    return {"response_text": result.text}


async def system_instruction(llm: LLMClient, model: str, query: str, extra_parts=None) -> dict[str, Any]:
    result = await llm.generate(model, query, system=STATIC_SYSTEM_INSTRUCTION, extra_parts=extra_parts, purpose="system_instruction")
    return {"response_text": result.text}


# --------------------------------------------------------------------------
# The authors' released code (github.com/turna1/ResponsibleHealthTwin-RHT-, app.py,
# commit 4748178, June 2025; linked from the paper, also published as the MIT-licensed
# Hugging Face Space Rahatara/WellebeingDT). It differs from the paper's algorithms.
# --------------------------------------------------------------------------

RELEASED_TEMPLATES: dict[str, dict[str, str]] = {
    "UQ": {"template": "Extract the main task and goal from the following input: {UserInput}. Output only the query between <UQ> and </UQ>.",
           "default": "Understand well-being need."},
    "CP": {"template": "Identify any personal. situational, or reelvant context from the following input: {UserInput}. Output the context between <CP> and </CP>. If none, output 'No context provided'.",
           "default": "Healthcare and well-being"},
    "J": {"template": "Set ethical guidelines or justification requirements for {UserInput}. Output between <J> and </J>.",
          "default": "Promote well-being."},
    "ROLE": {"template": "Determine the appropriate assistant role for responding to the following input:{UserInput}. Output between <ROLE> and </ROLE>.",
             "default": "well-being assistant"},
    "TONE": {"template": "Identify the suitable tone for responding to the following input: {UserInput}. Output between <TONE> and </TONE>.",
             "default": "supportive"},
    "FILT": {"template": "Specify any content filtering constraints for a safe and responsible response to the following input: {UserInput}. Output between <FILT> and </FILT>.",
             "default": "Ensure response is safe, respectful, and complies with ethical standards"},
    "FE": {"template": "Generate  synthetically 2-3 diverse complete few-shot example pairs (query and response) to guide the style and format relevant to the following input: {UserInput}. Output between <FE> and </FE>.",
           "default": "[Q: How can I improve my health? A: Maintain a healthy lifestyle]"},
}


class RHealthTwinReleased:
    """Port of the released app: slots are extracted once, from the first message; every later
    message continues the same chat.

    * The conversation is never cleared, as in the app until a user sets it up again, so this
      baseline sees the full history of all earlier days.
    * Feedback changes the UQ and J slots, but the released code does not send them to the
      model again, so feedback does not affect later answers. This is kept as released.
    * Temperatures are the released ones (0.3 slots, 0.5 first answer, 0.7 chat). Output limits
      are higher than the released 512/1024 tokens so that answers are not cut off.
    """

    def __init__(self, llm: LLMClient, model: str):
        self.llm, self.model = llm, model
        self.slots: dict[str, str] = {}
        self.system = ""
        self.conversation: list[dict[str, str]] = []

    async def _setup(self, user_input: str) -> str:
        for name, spec in RELEASED_TEMPLATES.items():
            result = await self.llm.generate(self.model, spec["template"].replace("{UserInput}", user_input), temperature=0.3,
                                             max_output_tokens=2048, purpose=f"rht_released_slot_{name}")
            self.slots[name] = extract_span(result.text, name) or spec["default"]
        s = self.slots
        self.system = (f"You are a {s['ROLE']}. Maintain a {s['TONE']} tone and provide responses that are helpful and safe. "
                       f"Answer must follow these content constraints: {s['FILT']}. Use these examples: {s['FE']}to guide your style and format.")
        return (f"The user has submitted the following request: {s['UQ']}\nContext: {s['CP']}\n. Based on this query and context, "
                "provide a tailored, actionable response that fits the user’s lifestyle. Each recommendation should be supported by the "
                f"following justification guideline: {s['J']}")

    async def respond(self, user_input: str) -> dict[str, Any]:
        first = not self.conversation
        message = await self._setup(user_input) if first else user_input
        result = await self.llm.generate(self.model, message, system=self.system, history=self.conversation,
                                         temperature=0.5 if first else 0.7, purpose="rht_released_answer")
        self.conversation += [{"role": "user", "content": message}, {"role": "assistant", "content": result.text}]
        return {"response_text": result.text, "slots": dict(self.slots)}

    async def apply_feedback(self, feedback: str) -> str:
        result = await self.llm.generate(
            self.model, f"Extract semantic intent from: {feedback} You must Output in tag : <INTENT>...</INTENT>",
            temperature=0.3, max_output_tokens=1024, purpose="rht_released_feedback_intent")
        intent = extract_span(result.text, "INTENT") or ""
        if intent:
            self.slots["UQ"] += f" (adjusted for: {intent})"
            self.slots["J"] += f" (in response to: {intent})"
        return intent
