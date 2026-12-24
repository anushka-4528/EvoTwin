"""Authorised knowledge base used by the RPE's Justification & Grounding module.

Each entry is a short, general public-health statement with its publisher.
Only these snippets are passed to the language model as grounding, and the
model is told not to cite anything else. The team should review every entry
against the original source before reporting results; add or edit entries
here rather than in prompts.
"""

GUIDELINES: dict[str, list[dict[str, str]]] = {
    "activity": [
        {
            "fact": "Adults should do at least 150-300 minutes of moderate-intensity (or 75-150 minutes of "
                    "vigorous-intensity) aerobic activity per week, plus muscle-strengthening activities on 2 or "
                    "more days a week. Some physical activity is better than none.",
            "title": "Physical activity fact sheet",
            "publisher": "World Health Organization",
            "url": "https://www.who.int/news-room/fact-sheets/detail/physical-activity",
        },
        {
            "fact": "Limiting time spent sedentary and replacing it with activity of any intensity has health benefits.",
            "title": "Guidelines on physical activity and sedentary behaviour (2020)",
            "publisher": "World Health Organization",
            "url": "https://www.who.int/news-room/fact-sheets/detail/physical-activity",
        },
    ],
    "sleep": [
        {
            "fact": "Most adults need 7 or more hours of sleep per night. Keeping a consistent sleep and wake time, "
                    "and avoiding caffeine, large meals and screens close to bedtime, supports better sleep.",
            "title": "Sleep guidance for adults",
            "publisher": "U.S. Centers for Disease Control and Prevention",
            "url": "",
        },
    ],
    "nutrition": [
        {
            "fact": "A healthy diet includes at least 400 g (five portions) of fruit and vegetables a day, keeps free "
                    "sugars below 10% of energy intake and salt below 5 g a day.",
            "title": "Healthy diet fact sheet",
            "publisher": "World Health Organization",
            "url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        },
    ],
    "hydration": [
        {
            "fact": "Total water needs vary with body size, activity and climate; reference intakes from all drinks "
                    "and food are about 2.7 L a day for women and 3.7 L a day for men. Thirst is a reasonable guide "
                    "for most healthy people.",
            "title": "Dietary Reference Intakes for Water (2004)",
            "publisher": "U.S. National Academies of Sciences, Engineering, and Medicine",
            "url": "",
        },
    ],
    "stress": [
        {
            "fact": "Practical stress-management skills include grounding yourself in the present moment, noticing "
                    "difficult thoughts without being pulled along by them, and acting on what matters to you.",
            "title": "Doing What Matters in Times of Stress (2020)",
            "publisher": "World Health Organization",
            "url": "",
        },
        {
            "fact": "Regular physical activity can reduce symptoms of depression and anxiety.",
            "title": "Physical activity fact sheet",
            "publisher": "World Health Organization",
            "url": "https://www.who.int/news-room/fact-sheets/detail/physical-activity",
        },
    ],
    "symptom": [
        {
            "fact": "Sudden face drooping, arm weakness or speech difficulty are stroke warning signs that need "
                    "emergency care immediately; chest pain, severe difficulty breathing or fainting also need "
                    "urgent assessment.",
            "title": "Stroke and emergency warning signs (F.A.S.T.)",
            "publisher": "NHS",
            "url": "",
        },
    ],
}


def grounding_for(topics: set[str], limit: int = 3) -> list[dict[str, str]]:
    snippets: list[dict[str, str]] = []
    for topic in ("symptom", "stress", "nutrition", "hydration", "sleep", "activity"):
        if topic in topics:
            for entry in GUIDELINES[topic]:
                if entry not in snippets:
                    snippets.append(entry)
    return snippets[:limit]
