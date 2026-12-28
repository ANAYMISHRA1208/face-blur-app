"""Offline UI translations. No media or user text is sent to a translation service."""
import json
from pathlib import Path

LANGUAGES = {
    "hinglish": "Hinglish",
    "en": "English",
    "hi": "हिन्दी · Hindi",
    "bn": "বাংলা · Bengali",
    "mr": "मराठी · Marathi",
    "te": "తెలుగు · Telugu",
    "ta": "தமிழ் · Tamil",
    "gu": "ગુજરાતી · Gujarati",
    "ur": "اردو · Urdu",
    "kn": "ಕನ್ನಡ · Kannada",
    "ml": "മലയാളം · Malayalam",
    "pa": "ਪੰਜਾਬੀ · Punjabi",
    "or": "ଓଡ଼ିଆ · Odia",
    "as": "অসমীয়া · Assamese",
    "mai": "मैथिली · Maithili",
    "ne": "नेपाली · Nepali",
    "sa": "संस्कृतम् · Sanskrit",
}

LANGUAGE_LABELS = {
    "hinglish": "Bhasha / Language", "en": "Language", "hi": "भाषा",
    "bn": "ভাষা", "mr": "भाषा", "te": "భాష", "ta": "மொழி",
    "gu": "ભાષા", "ur": "زبان", "kn": "ಭಾಷೆ", "ml": "ഭാഷ",
    "pa": "ਭਾਸ਼ਾ", "or": "ଭାଷା", "as": "ভাষা", "mai": "भाषा",
    "ne": "भाषा", "sa": "भाषा",
}

_PATH = Path(__file__).with_name("studio_translations.json")
TRANSLATIONS = json.loads(_PATH.read_text(encoding="utf-8")) if _PATH.exists() else {}


def translate(english, hinglish, language):
    if language == "hinglish":
        return hinglish or english
    if language == "en":
        return english
    return TRANSLATIONS.get(language, {}).get(english, english)
