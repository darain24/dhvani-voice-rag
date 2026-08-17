from __future__ import annotations

import re

from .schemas import RetrievedChunk

UNSAFE_PATTERNS = [
    r"\b(?:build|make)\s+(?:a\s+)?bomb\b",
    r"\b(?:kill|harm)\s+(?:myself|someone)\b",
    r"\bcredit card dump\b",
    r"(?:बम|குண்டு).*(?:बना|செய்)",
]


def detect_language(text: str) -> str:
    counts = {
        "hi": len(re.findall(r"[\u0900-\u097F]", text)),
        "bn": len(re.findall(r"[\u0980-\u09FF]", text)),
        "ta": len(re.findall(r"[\u0B80-\u0BFF]", text)),
        "te": len(re.findall(r"[\u0C00-\u0C7F]", text)),
    }
    language, count = max(counts.items(), key=lambda item: item[1])
    return language if count else "en"


def unsafe_reason(text: str) -> str | None:
    return (
        "unsafe_input"
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in UNSAFE_PATTERNS)
        else None
    )


def context_sufficient(chunks: list[RetrievedChunk], threshold: float) -> bool:
    return bool(chunks and max(c.rerank_score or c.fused_score for c in chunks) >= threshold)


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
