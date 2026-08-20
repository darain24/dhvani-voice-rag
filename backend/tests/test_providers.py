import pytest

from app import providers
from app.config import Settings
from app.languages import SUPPORTED_LANGUAGES
from app.providers import ProviderRouter, _canonical_content_type, refusal
from app.schemas import RetrievedChunk


@pytest.mark.parametrize(
    ("browser_type", "provider_type"),
    [
        ("audio/webm;codecs=opus", "audio/webm"),
        ("video/webm; codecs=vp8,opus", "video/webm"),
        ("audio/mp4;codecs=mp4a.40.2", "audio/mp4"),
        ("audio/ogg", "audio/ogg"),
        ("", "application/octet-stream"),
    ],
)
def test_canonical_content_type(browser_type: str, provider_type: str):
    assert _canonical_content_type(browser_type) == provider_type


async def test_transcription_falls_back_to_groq(monkeypatch):
    calls = {"sarvam": 0, "groq": 0}

    async def sarvam_failure(*args, **kwargs):
        calls["sarvam"] += 1
        raise RuntimeError("Sarvam transcription failed (HTTP 402): No credits available.")

    async def groq_success(*args, **kwargs):
        calls["groq"] += 1
        return {"text": "What is photosynthesis?", "language": "English"}

    monkeypatch.setattr(providers, "transcribe_sarvam", sarvam_failure)
    monkeypatch.setattr(providers, "transcribe_groq", groq_success)
    settings = Settings(sarvam_api_key="sarvam-key", groq_api_key="groq-key")

    result = await providers.transcribe_audio(b"audio", "voice.webm", "audio/webm", settings)

    assert result["text"] == "What is photosynthesis?"
    assert result["transcription_provider"] == "groq-whisper"
    assert calls == {"sarvam": 1, "groq": 1}


async def test_router_reuses_one_transcription_http_client(monkeypatch):
    clients = []

    async def sarvam_success(*args, **kwargs):
        clients.append(kwargs["client"])
        return {"transcript": "What is a corporation?", "language_code": "en-IN"}

    monkeypatch.setattr(providers, "transcribe_sarvam", sarvam_success)
    router = ProviderRouter(Settings(sarvam_api_key="sarvam-key"))
    try:
        await router.transcribe(b"first", "first.webm", "audio/webm")
        await router.transcribe(b"second", "second.webm", "audio/webm")
    finally:
        await router.close()

    assert len(clients) == 2
    assert clients[0] is clients[1]


async def test_cerebras_generation_has_no_llm_fallback(monkeypatch):
    settings = Settings(
        app_mode="live",
        llm_provider="cerebras",
        llm_fallback_enabled=False,
        cerebras_api_key="cerebras-key",
        groq_api_key="groq-key",
    )
    router = ProviderRouter(settings)
    calls = {"cerebras": 0, "groq": 0}

    async def cerebras_failure(*args, **kwargs):
        calls["cerebras"] += 1
        raise RuntimeError("credit unavailable")

    async def groq_success(*args, **kwargs):
        calls["groq"] += 1
        return "This must not be called."

    monkeypatch.setattr(router.providers["cerebras"], "generate", cerebras_failure)
    monkeypatch.setattr(router.providers["groq"], "generate", groq_success)
    chunks = [
        RetrievedChunk(
            id="1",
            text="A corporation is a legal entity.",
            language="en",
            source_passage_id="1",
            language_match=True,
        )
    ]

    with pytest.raises(RuntimeError, match="cerebras"):
        await router.generate("What is a corporation?", "en", chunks)

    assert calls == {"cerebras": 1, "groq": 0}


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_every_supported_language_has_a_localized_refusal(language):
    assert refusal(language) != "Insufficient grounded context."
