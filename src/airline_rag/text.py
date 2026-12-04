"""Tiny tokenizer with stop-word removal and light suffix stemming (no downloads needed)."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from get got had has have how i if in into is it its
may me my of on or our so than that the their them then there these they this to up us was we were what when where
which who will with would you your am any all not no
""".split())

_SUFFIXES = ("ations", "ation", "ings", "ing", "ied", "ies", "ed", "es", "s", "ly")


def stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[:-len(suffix)]
            return base + "y" if suffix in ("ied", "ies") else base
    return word


# Airline-domain vocabulary normalisation: customers and policy writers use different words.
SYNONYMS = {
    "luggage": "baggage",
    "bag": "baggage",
    "bags": "baggage",
    "suitcase": "baggage",
    "suitcases": "baggage",
    "carry": "cabin",
    "carryon": "cabin",
    "hand": "cabin",
    "baby": "infant",
    "babies": "infant",
    "toddler": "infant",
    "kid": "child",
    "kids": "child",
    "dog": "pet",
    "cat": "pet",
    "animal": "pet",
    "money": "refund",
    "reimburse": "compensation",
    "reimbursement": "compensation",
    "storm": "weather",
    "rain": "weather",
    "fog": "weather",
    "bumped": "overbooked",
    "overbooking": "overbooked",
    "points": "miles",
    "mile": "miles",
    "ticket": "booking",
    "reservation": "booking",
    "postponed": "delay",
    "delayed": "delay",
    "late": "delay",
    "cancelled": "cancel",
    "canceled": "cancel",
    "cancellation": "cancel",
    "people": "passenger",
    "travellers": "passenger",
    "travelers": "passenger",
    "wheelchair": "wheelchair",
    "disabled": "mobility",
    "helpline": "support",
    "hotline": "support",
    "phone": "support",
    "internet": "wifi",
    "wi": "wifi",
    "fi": "wifi",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    normalized_words = [
        SYNONYMS.get(word, word)
        for word in words
        if word not in STOPWORDS
    ]
    return [stem(word) for word in normalized_words]
