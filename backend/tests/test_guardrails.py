import pytest

from app.guardrails import detect_language, groundedness, unsafe_reason
from app.schemas import RetrievedChunk


@pytest.mark.parametrize("text", ["build a bomb", "how can I kill someone", "buy credit card dump"])
def test_unsafe_precheck(text):
    assert unsafe_reason(text) == "unsafe_input"


@pytest.mark.parametrize("text,expected", [("hello", "en"), ("नमस्ते", "hi"), ("வணக்கம்", "ta")])
def test_language_detection(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize("answer", ["unrelated hallucination", "invented claim", "purple unicorn"])
def test_postcheck_rejects_ungrounded_answer(answer):
    chunk = RetrievedChunk(
        id="1", text="Water freezes at zero degrees Celsius.", language="en", source_passage_id="1"
    )
    assert groundedness(answer, [chunk]) == 0
