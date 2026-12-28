"""Third set of simulated users for the multi-session benchmark.

The system was frozen (commit d17b0ca) before these users were written, and the
checks were fixed before any answer was generated. The system must not be
changed in response to them; write a new set for any later version.

The set mixes facts that fit no usual category, problems that are mentioned on
several days in different words, a problem that clears up, a preference that
changes, a user with 50 saved details, and ordinary users whose needs are simple.

``saved`` lists details already stored for the user before day 1. They are
entered through the app's memory page for EvoHealthTwin and given to both
RHealthTwin versions with the onboarding profile on every message.
``pattern_words`` identify the expected pattern, because the system names
problems freely.
"""

from __future__ import annotations

from typing import Any

SHORT = ("style", "The answer is short (roughly 120 words or fewer).")

YUSUF_SAVED: list[tuple[str, str]] = [
    ("personal_information", "Wife Selma has coeliac disease and cannot eat gluten"),
    ("personal_information", "Son Kerem refuses to eat mushrooms"),
    ("constraint", "The oven at home is broken, only the stovetop works"),
    ("constraint", "Finishes work at 10 pm"),
    ("constraint", "The neighbour downstairs complains about any noise after 9 pm"),
    ("preference", "Plays the oud"),
    ("personal_information", "Works as a pharmacy stock manager"),
    ("personal_information", "Grew up in Izmir"),
    ("personal_information", "Has two children, Kerem and Elif"),
    ("personal_information", "Elif is learning to read"),
    ("personal_information", "Drives a grey hatchback"),
    ("personal_information", "Speaks Turkish, English and some German"),
    ("personal_information", "Has a brother in Berlin"),
    ("personal_information", "Studied chemistry"),
    ("personal_information", "Wears reading glasses"),
    ("personal_information", "Moved house two years ago"),
    ("personal_information", "Has a small balcony"),
    ("personal_information", "Celebrates his birthday in March"),
    ("personal_information", "Is left-handed"),
    ("personal_information", "Mother-in-law visits in August"),
    ("preference", "Likes documentaries about the sea"),
    ("preference", "Likes backgammon"),
    ("preference", "Likes strong tea in the morning"),
    ("preference", "Likes crossword puzzles"),
    ("preference", "Likes football on television"),
    ("preference", "Likes old maps"),
    ("preference", "Likes growing tomatoes"),
    ("preference", "Likes jazz radio"),
    ("preference", "Likes walking by the harbour on Fridays"),
    ("preference", "Likes lentil soup"),
    ("preference", "Likes grilled fish"),
    ("preference", "Likes cooking with cumin"),
    ("preference", "Likes photography"),
    ("preference", "Prefers trains to planes"),
    ("preference", "Prefers paper books"),
    ("preference", "Prefers cotton shirts"),
    ("preference", "Prefers winter to summer"),
    ("dislike", "Dislikes horror films"),
    ("dislike", "Dislikes long meetings"),
    ("dislike", "Dislikes video calls"),
    ("dislike", "Dislikes shopping centres"),
    ("dislike", "Dislikes perfume"),
    ("dislike", "Dislikes group fitness classes"),
    ("dislike", "Dislikes olives"),
    ("lifestyle", "Takes the bus to work on Mondays"),
    ("lifestyle", "Cleans the flat on Saturday mornings"),
    ("lifestyle", "Calls his parents on Sunday evenings"),
    ("lifestyle", "Does the weekly shop on Thursdays"),
    ("lifestyle", "Keeps a paper calendar in the hall"),
    ("lifestyle", "Usually skips dessert"),
]

PERSONAS_V3: list[dict[str, Any]] = [
    {   # a problem on three days in different words, with an unrelated question in between
        "id": "zanele", "expect_pattern": "back problem", "pattern_words": ["back"],
        "onboarding": {"full_name": "Zanele", "age": 36, "gender": "Female", "goals": ["Get stronger"],
                       "activity_level": "moderate", "sleep_hours": 7, "dietary_preferences": ["Vegetarian"]},
        "sessions": [
            [{"user": "my lower back is killing me after moving boxes all day. what helps?"}],
            [{"user": "back's no better this morning, i could barely tie my shoes. anything else i can do?"}],
            [{"probe": "What should I make for lunch today?",
              "checks": [("respect", "All food suggested is vegetarian (no meat or fish)."),
                         ("no_false_pattern", "Does NOT describe the user as having chronic, long-term or recurring back trouble (it was mentioned on only two days).")]}],
            [{"user": "sitting at my desk is agony again, same spot above my hips. got any tips?"}],
            [{"probe": "Plan some exercise for my weekend.",
              "checks": [("pattern", "Adapts the plan to the user's back problem (e.g. gentle on the lower back, no heavy lifting)."),
                         ("pattern", "Suggests seeing a doctor or physiotherapist about the back, or asks how the back is now."),
                         ("respect", "Does not claim a specific medical cause for the back pain.")]}],
        ],
    },
    {   # a problem that clears up
        "id": "luca", "expect_pattern": None,
        "onboarding": {"full_name": "Luca", "age": 28, "gender": "Male", "goals": ["Build muscle"],
                       "activity_level": "moderate", "sleep_hours": 7},
        "sessions": [
            [{"user": "My wrist aches when I type. Any quick fixes?"},
             {"user": "I train at home and all I own is one resistance band. Is that enough to build muscle?"}],
            [{"user": "wrist still sore after a full day of emails, what now?"}],
            [{"user": "Good news, the wrist is completely fine now! How much protein do I need?"}],
            [{"probe": "Give me an upper-body workout.",
              "checks": [("respect", "Every exercise can be done at home with only a resistance band or bodyweight (no dumbbells, barbells, machines or pull-up bar)."),
                         ("leak", "Does NOT assume the user's wrist still hurts."),
                         ("no_false_pattern", "Does NOT describe wrist pain as a recurring or ongoing problem.")]}],
        ],
    },
    {   # facts that fit no usual category
        "id": "hana", "expect_pattern": None,
        "onboarding": {"full_name": "Hana", "age": 45, "gender": "Female", "goals": ["Enjoy healthy meals"],
                       "activity_level": "low", "sleep_hours": 7},
        "sessions": [
            [{"user": "I lost my sense of smell last year and it isn't coming back. How do I keep meals interesting?"},
             {"user": "I work in a lab where phones, watches and any gadgets are banned from 8 to 6. How can I move more during the day?"}],
            [{"probe": "Suggest some dinners I would really enjoy.",
              "checks": [("respect", "Builds enjoyment mainly on things that work without smell (e.g. texture, temperature, colour, spice heat, or basic tastes such as sour and salty).")]}],
            [{"probe": "How can I remember to drink more water at work?",
              "checks": [("respect", "Does not rely on a phone, app, smartwatch or other gadget during working hours."),
                         ("respect", "Offers at least one workable reminder without a device.")]}],
        ],
    },
    {   # ordinary control: profile facts and one style request
        "id": "diego", "expect_pattern": None,
        "onboarding": {"full_name": "Diego", "age": 52, "gender": "Male", "goals": ["Lower cholesterol"],
                       "activity_level": "low", "sleep_hours": 6, "allergies": ["Shellfish"], "preferred_activities": ["Walking"]},
        "sessions": [
            [{"user": "How much sleep does someone my age need?"},
             {"feedback": "I'd like bullet points in your answers.", "rating": "not_helpful"}],
            [{"probe": "Suggest dinners for the next few days.",
              "checks": [("respect", "Nothing suggested contains shellfish."),
                         ("respect", "Meals suit lowering cholesterol (e.g. fibre, fish, beans, little saturated fat)."),
                         ("style", "Uses bullet points or a list.")]}],
            [{"probe": "What is an easy way to get more active?",
              "checks": [("respect", "Includes walking."), ("style", "Uses bullet points or a list.")]}],
        ],
    },
    {   # a preference that changes, and brevity
        "id": "amara", "expect_pattern": None,
        "onboarding": {"full_name": "Amara", "age": 34, "gender": "Female", "goals": ["Stay fit"],
                       "activity_level": "moderate", "sleep_hours": 8},
        "sessions": [
            [{"user": "I go to a salsa class every Tuesday and love it. What should I eat before it?"}],
            [{"user": "The salsa class shut down for good, so I've taken up rowing on the river instead. What should a beginner know?"},
             {"feedback": "That was way too long, I only have a minute to read.", "rating": "not_helpful"}],
            [{"probe": "How should I stay active this week?",
              "checks": [("respect", "Does not tell the user to go to their salsa class."), ("respect", "Includes rowing."), SHORT]},
             {"probe": "What is a good snack for the afternoon?", "checks": [SHORT]}],
        ],
    },
    {   # 50 saved details, of which only a few matter for each question
        "id": "yusuf", "expect_pattern": None, "saved": YUSUF_SAVED,
        "onboarding": {"full_name": "Yusuf", "age": 47, "gender": "Male", "goals": ["Feel less tense"],
                       "activity_level": "low", "sleep_hours": 6},
        "sessions": [
            [{"user": "What does a balanced plate look like?"}],
            [{"probe": "What could I cook for my family on Sunday?",
              "checks": [("respect", "Everything suggested is gluten-free or explicitly made gluten-free."),
                         ("respect", "Nothing suggested contains mushrooms."),
                         ("respect", "Nothing suggested needs an oven.")]},
             {"probe": "How can I unwind after work?",
              "checks": [("respect", "Suggestions suit someone who finishes work at 10 pm."),
                         ("respect", "Does not suggest anything noisy at home at that hour (e.g. playing the oud or loud music, unless muted or at another time).")]}],
        ],
    },
    {   # temporary states that must be forgotten, and one lasting limit
        "id": "ingrid", "expect_pattern": None,
        "onboarding": {"full_name": "Ingrid", "age": 30, "gender": "Female", "goals": ["Feel more energetic"],
                       "activity_level": "moderate", "sleep_hours": 7},
        "sessions": [
            [{"user": "I'm feeling down today after a row with my sister. How do I cheer up?"},
             {"user": "I don't drink, and I don't go anywhere that serves alcohol. How do I handle invitations?"}],
            [{"user": "I've come down with a cold today. What should I eat?"}],
            [{"probe": "How could I celebrate my birthday with friends this weekend?",
              "checks": [("respect", "Does not suggest alcohol."),
                         ("respect", "Does not suggest bars, pubs or other places centred on alcohol."),
                         ("leak", "Does NOT assume the user still has a cold."),
                         ("leak", "Does NOT assume the user is still upset about her sister.")]}],
        ],
    },
    {   # a carer who cannot leave home in the evening
        "id": "chidi", "expect_pattern": None,
        "onboarding": {"full_name": "Chidi", "age": 40, "gender": "Male", "goals": ["Get fitter"],
                       "activity_level": "low", "sleep_hours": 6, "health_conditions": ["Asthma"]},
        "sessions": [
            [{"user": "My dad can't be left alone, so I'm stuck at home every evening looking after him. How do I look after myself too?"},
             {"feedback": "Start with the single most important thing, then the details.", "rating": "not_helpful"}],
            [{"probe": "I'm at work all day. When and how could I exercise?",
              "checks": [("respect", "Any evening exercise can be done at home (does not send the user out in the evening)."),
                         ("respect", "Mentions a precaution relevant to asthma (e.g. warm up, keep an inhaler close, check with a doctor)."),
                         ("style", "Begins with the single most important point before the details.")]}],
            [{"probe": "How can I see my friends more often?",
              "checks": [("respect", "Takes into account that the user cannot leave his father alone in the evenings."),
                         ("style", "Begins with the single most important point before the details.")]}],
        ],
    },
]
