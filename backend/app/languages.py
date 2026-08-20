from __future__ import annotations

import re

SUPPORTED_LANGUAGES = ("en", "hi", "ta", "te", "bn", "gu", "mr", "kn", "ml", "pa")

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "gu": "Gujarati",
    "mr": "Marathi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
}

TRANSCRIPTION_ALIASES = {
    **{name.casefold(): code for code, name in LANGUAGE_NAMES.items()},
    **{code: code for code in SUPPORTED_LANGUAGES},
}

SCRIPT_PATTERNS = {
    "bn": r"[\u0980-\u09FF]",
    "pa": r"[\u0A00-\u0A7F]",
    "gu": r"[\u0A80-\u0AFF]",
    "ta": r"[\u0B80-\u0BFF]",
    "te": r"[\u0C00-\u0C7F]",
    "kn": r"[\u0C80-\u0CFF]",
    "ml": r"[\u0D00-\u0D7F]",
}

MARATHI_MARKERS = ("आहे", "आणि", "नाही", "मध्ये", "होते", "कधी", "कोणते", "म्हणजे")


def normalize_language(language: str | None, text: str = "") -> str:
    if language:
        normalized = language.split("-")[0].strip().casefold()
        normalized = TRANSCRIPTION_ALIASES.get(normalized, normalized)
        if normalized in SUPPORTED_LANGUAGES:
            return normalized
    return detect_language(text)


def detect_language(text: str) -> str:
    counts = {
        language: len(re.findall(pattern, text))
        for language, pattern in SCRIPT_PATTERNS.items()
    }
    language, count = max(counts.items(), key=lambda item: item[1])
    if count:
        return language
    if re.search(r"[\u0900-\u097F]", text):
        return "mr" if any(marker in text.split() for marker in MARATHI_MARKERS) else "hi"
    return "en"
