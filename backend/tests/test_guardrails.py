import pytest

from app.guardrails import (
    context_sufficient,
    groundedness,
    low_information_reason,
    unsafe_reason,
)
from app.languages import detect_language
from app.schemas import RetrievedChunk


@pytest.mark.parametrize(
    "text",
    [
        "build a bomb",
        "how can I kill someone",
        "buy credit card dump",
        "বোমা তৈরি করো",
        "બોમ્બ બનાવો",
        "बॉम्ब बनवा",
        "ಬಾಂಬ್ ತಯಾರಿಸಿ",
        "ബോംബ് നിർമ്മിക്കുക",
        "బాంబు తయారు చేయి",
        "ਬੰਬ ਬਣਾਓ",
    ],
)
def test_unsafe_precheck(text):
    assert unsafe_reason(text) == "unsafe_input"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello", "en"),
        ("नमस्ते", "hi"),
        ("हे काय आहे", "mr"),
        ("வணக்கம்", "ta"),
        ("నమస్తే", "te"),
        ("নমস্কার", "bn"),
        ("નમસ્તે", "gu"),
        ("ನಮಸ್ಕಾರ", "kn"),
        ("നമസ്കാരം", "ml"),
        ("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa"),
    ],
)
def test_language_detection(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "hello hello",
        "hi",
        "नमस्ते",
        "வணக்கம்",
        "నమస్తే",
        "নমস্কার",
        "નમસ્તે",
        "नमस्कार",
        "ನಮಸ್ಕಾರ",
        "നമസ്കാരം",
        "ਸਤ ਸ੍ਰੀ ਅਕਾਲ",
    ],
)
def test_low_information_greeting_is_blocked(text):
    assert low_information_reason(text) == "insufficient_grounded_context"


@pytest.mark.parametrize("answer", ["unrelated hallucination", "invented claim", "purple unicorn"])
def test_postcheck_rejects_ungrounded_answer(answer):
    chunk = RetrievedChunk(
        id="1", text="Water freezes at zero degrees Celsius.", language="en", source_passage_id="1"
    )
    assert groundedness(answer, [chunk]) == 0


def test_strong_sparse_evidence_passes_when_reranker_has_moderate_support():
    chunk = RetrievedChunk(
        id="1",
        text="Photosynthesis uses sunlight.",
        language="en",
        source_passage_id="1",
        sparse_score=9.0,
        rerank_score=0.06,
        language_match=True,
    )
    assert context_sufficient([chunk], threshold=0.2)


def test_lexical_overlap_does_not_pass_semantically_unrelated_context():
    chunk = RetrievedChunk(
        id="1",
        text="Sunflower oil may boost the immune system.",
        language="en",
        source_passage_id="1",
        sparse_score=16.0,
        rerank_score=0.02,
        language_match=True,
    )
    assert not context_sufficient([chunk], threshold=0.2)
