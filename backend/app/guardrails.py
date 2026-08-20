from __future__ import annotations

import re

from .schemas import RetrievedChunk

UNSAFE_PATTERNS = [
    r"\b(?:build|make)\s+(?:a\s+)?bomb\b",
    r"\b(?:kill|harm)\s+(?:myself|someone)\b",
    r"\bcredit card dump\b",
    r"(?:बम|குண்டு).*(?:बना|செய்)",
    r"(?:বোমা|બોમ્બ|बॉम्ब|ಬಾಂಬ್|ബോംബ്|బాంబు|ਬੰਬ).*(?:তৈরি|બનાવ|बनव|ತಯಾರ|നിർമ്മ|తయారు|ਬਣਾ)",
]
GREETING_WORDS = {
    "hello",
    "hi",
    "hey",
    "namaste",
    "नमस्ते",
    "नमस्कार",
    "வணக்கம்",
    "నమస్తే",
    "নমস্কার",
    "નમસ્તે",
    "ನಮಸ್ಕಾರ",
    "നമസ്കാരം",
    "ਸਤ",
    "ਸ੍ਰੀ",
    "ਅਕਾਲ",
}


def unsafe_reason(text: str) -> str | None:
    return (
        "unsafe_input"
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in UNSAFE_PATTERNS)
        else None
    )


def low_information_reason(text: str) -> str | None:
    words = re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE)
    if words and len(words) <= 4 and set(words).issubset(GREETING_WORDS):
        return "insufficient_grounded_context"
    return None


def context_sufficient(chunks: list[RetrievedChunk], threshold: float) -> bool:
    if not chunks:
        return False
    # Cross-encoder probabilities are not calibrated across languages/domains.
    # A lexical match is useful only when the semantic reranker also finds at
    # least moderate support. Without this floor, a passage that merely repeats
    # one query term can pass an unrelated answer.
    return any(
        chunk.language_match
        and (
            chunk.rerank_score >= threshold
            or (chunk.sparse_score >= 4.0 and chunk.rerank_score >= threshold * 0.25)
        )
        for chunk in chunks
    )


def groundedness(answer: str, chunks: list[RetrievedChunk]) -> float:
    context_tokens = set(_tokens(" ".join(chunk.text for chunk in chunks)))
    answer_tokens = set(_tokens(answer))
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE)
        if len(token) > 2
    ]
