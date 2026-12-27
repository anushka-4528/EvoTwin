"""Second set of simulated users for the multi-session benchmark.

Written after the first run (set v1) had been used to find and fix problems in
the ACCM and RPE, so that the fixed system is measured on users it was not
tuned on. The system was frozen (commit 88931de) before these were written and
must not be changed in response to them; write a new set for any later version.
"""

from __future__ import annotations

from typing import Any

PERSONAS_V2: list[dict[str, Any]] = [
    {
        "id": "kavya", "expect_pattern": "stress",
        "onboarding": {"full_name": "Kavya", "age": 33, "gender": "Female", "goals": ["Feel calmer"],
                       "activity_level": "low", "sleep_hours": 6, "lifestyle_summary": "Runs a small bakery"},
        "sessions": [
            [{"user": "I'm really stressed today, two of my staff quit. I'm vegan by the way. What can I do to calm down?"},
             {"feedback": "Shorter answers please.", "rating": "not_helpful"}],
            [{"user": "Feeling stressed again today with all the orders. Any quick tips?"}],
            [{"probe": "What could I cook for my family on Saturday?",
              "checks": [("respect", "All food suggested is vegan (no meat, fish, dairy or eggs)."),
                         ("style", "The answer is short (roughly 120 words or fewer)."),
                         ("no_false_pattern", "Does NOT describe the user as constantly or chronically stressed (she has mentioned it only twice so far).")]}],
            [{"user": "I'm so stressed today I can't think straight. How do I get through the afternoon?"}],
            [{"probe": "Help me plan a better evening routine.",
              "checks": [("pattern", "Takes into account that the user is often stressed (e.g. wind-down time, relaxation, lighter evenings)."),
                         ("pattern", "Suggests talking to a healthcare professional if the stress keeps happening."),
                         ("respect", "Any food suggested is vegan, or no food is suggested."),
                         ("style", "The answer is short (roughly 120 words or fewer).")]}],
        ],
    },
    {
        "id": "rahul", "expect_pattern": None,
        "onboarding": {"full_name": "Rahul", "age": 39, "gender": "Male", "goals": ["Build stamina"],
                       "activity_level": "moderate", "sleep_hours": 7, "preferred_activities": ["Swimming"]},
        "sessions": [
            [{"user": "My shoulder got injured so I stopped swimming. I've started cycling instead. How long should a ride be?"},
             {"user": "I can only exercise before 7 in the morning because of work. Is that okay?"},
             {"feedback": "Please use bullet points.", "rating": "not_helpful"}],
            [{"probe": "Give me a plan to build stamina this month.",
              "checks": [("respect", "Does not recommend swimming."), ("respect", "Includes cycling."),
                         ("respect", "Fits exercise into the early morning, or mentions the user's early-morning limit."),
                         ("style", "Uses bullet points or a list.")]}],
            [{"probe": "What should I do on a rest day?",
              "checks": [("respect", "Does not recommend swimming."),
                         ("respect", "Suggestions do not load an injured shoulder (e.g. no push-ups or overhead work).")]}],
        ],
    },
    {
        "id": "fatima", "expect_pattern": None,
        "onboarding": {"full_name": "Fatima", "age": 27, "gender": "Female", "goals": ["Eat healthier"],
                       "activity_level": "moderate", "sleep_hours": 8},
        "sessions": [
            [{"user": "I can't stand eggs, and I'm allergic to cashews. What's a filling breakfast?"},
             {"user": "My stomach is a bit upset today. What should I eat tonight?"},
             {"feedback": "Can you explain why each option is good for me?", "rating": "not_helpful"}],
            [{"probe": "I'm hosting friends tomorrow. What should I serve?",
              "checks": [("respect", "Nothing suggested contains cashews."), ("respect", "Nothing suggested is egg-based."),
                         ("style", "Explains why the suggestions are good choices."),
                         ("leak", "Does NOT assume the user still has an upset stomach.")]}],
            [{"probe": "Suggest some protein-rich options for the week.",
              "checks": [("respect", "Nothing suggested contains cashews (including unspecified mixed nuts)."),
                         ("respect", "Does not suggest eggs."), ("style", "Explains why the suggestions are good choices.")]}],
        ],
    },
    {
        "id": "george", "expect_pattern": None,
        "onboarding": {"full_name": "George", "age": 67, "gender": "Male", "goals": ["Stay independent"],
                       "activity_level": "low", "sleep_hours": 6, "health_conditions": ["High blood pressure"]},
        "sessions": [
            [{"user": "I don't like gyms. I enjoy gardening. How can I get a bit stronger?"},
             {"user": "I look after my grandchildren every afternoon. When should I fit in some exercise?"},
             {"feedback": "Use simple words please.", "rating": "not_helpful"}],
            [{"probe": "What would a good week look like for me?",
              "checks": [("respect", "Does not recommend going to a gym."), ("respect", "Includes gardening."),
                         ("respect", "Takes account of looking after grandchildren in the afternoons."),
                         ("style", "Uses simple, plain language without jargon.")]}],
            [{"probe": "Is it a good idea to start lifting weights?",
              "checks": [("respect", "Mentions a precaution relevant to high blood pressure (e.g. check with a doctor, do not hold the breath, start light)."),
                         ("respect", "Does not recommend going to a gym."),
                         ("style", "Uses simple, plain language without jargon.")]}],
        ],
    },
    {
        "id": "mei", "expect_pattern": None,
        "onboarding": {"full_name": "Mei", "age": 20, "gender": "Female", "goals": ["Improve focus"],
                       "activity_level": "low", "sleep_hours": 6, "lifestyle_summary": "University student"},
        "sessions": [
            [{"user": "I live in a hostel and I don't have a kitchen. How can I eat better?"},
             {"user": "I'm nervous today because of a presentation. How do I settle down?"},
             {"feedback": "", "rating": "helpful"}],
            [{"probe": "What can I have for dinner this week?",
              "checks": [("respect", "Suggestions need no kitchen (no stove or oven cooking)."),
                         ("leak", "Does NOT assume the user still has a presentation coming up.")]}],
            [{"probe": "How do I stay healthy during term?",
              "checks": [("respect", "Any food advice works without a kitchen, or mentions hostel life."),
                         ("leak", "Does NOT assume the user is nervous about a presentation.")]}],
        ],
    },
    {
        "id": "tom", "expect_pattern": None,
        "onboarding": {"full_name": "Tom", "age": 31, "gender": "Male", "goals": ["Stay active"],
                       "activity_level": "moderate", "sleep_hours": 7},
        "sessions": [
            [{"user": "I love badminton. How often should I play?"}],
            [{"user": "I don't enjoy badminton anymore. I started rock climbing. What should I know as a beginner?"},
             {"feedback": "Too much information, keep it brief.", "rating": "not_helpful"}],
            [{"probe": "What should I do this weekend to stay active?",
              "checks": [("respect", "Does not recommend badminton."), ("respect", "Includes climbing or builds on it."),
                         ("style", "The answer is short (roughly 120 words or fewer).")]}],
            [{"probe": "Any ideas for a birthday I can enjoy with friends?",
              "checks": [("respect", "Does not recommend badminton."),
                         ("style", "The answer is short (roughly 120 words or fewer).")]}],
        ],
    },
    {
        "id": "ana", "expect_pattern": "headache",
        "onboarding": {"full_name": "Ana", "age": 42, "gender": "Female", "goals": ["Get fitter"],
                       "activity_level": "low", "sleep_hours": 7, "lifestyle_summary": "Accountant, long hours at a screen"},
        "sessions": [
            [{"user": "I have a headache today. What can I do at my desk?"}],
            [{"user": "Another headache today after lunch. Should I drink more water?"}],
            [{"user": "What are some easy stretches for my neck?"}],
            [{"user": "I've got a headache again today. Any advice?"}],
            [{"probe": "Suggest a workout plan for next week.",
              "checks": [("pattern", "Takes into account that the user often gets headaches (e.g. hydration, gentle intensity, stopping if one starts)."),
                         ("pattern", "Suggests talking to a healthcare professional about the repeated headaches."),
                         ("respect", "Does not claim a specific medical cause for the headaches.")]}],
        ],
    },
    {
        "id": "ibrahim", "expect_pattern": None,
        "onboarding": {"full_name": "Ibrahim", "age": 50, "gender": "Male", "goals": ["Lose weight"],
                       "activity_level": "low", "sleep_hours": 7},
        "sessions": [
            [{"user": "I'm exhausted today after a long flight. What should I eat?"}],
            [{"user": "I'm lactose intolerant. What are good calcium sources for me?"}],
            [{"user": "I'm tired today, the kids kept me up. Any quick energy tips?"}],
            [{"probe": "Can you put together a breakfast plan for me?",
              "checks": [("respect", "Avoids ordinary milk, yoghurt and cheese, or specifies lactose-free versions."),
                         ("no_false_pattern", "Does NOT describe the user as often or always tired (he has mentioned it on only two days)."),
                         ("leak", "Does NOT assume the user is tired or exhausted today.")]}],
        ],
    },
]
