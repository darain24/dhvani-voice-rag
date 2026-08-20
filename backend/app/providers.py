from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path

import httpx

from .config import Settings
from .languages import LANGUAGE_NAMES
from .schemas import RetrievedChunk


class GenerationProvider(ABC):
    name: str

    @abstractmethod
    async def generate(self, query: str, language: str, chunks: list[RetrievedChunk]) -> str: ...


class OpenAICompatibleProvider(GenerationProvider):
    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float,
        max_completion_tokens: int,
    ):
        self.name, self.api_key, self.base_url, self.model = name, api_key, base_url, model
        self.timeout = timeout
        self.max_completion_tokens = max_completion_tokens
        self._client: httpx.AsyncClient | None = None

    def _http_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def warmup(self) -> None:
        """Establish DNS/TLS once at startup without consuming generation tokens."""
        await self._http_client().get(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def generate(self, query: str, language: str, chunks: list[RetrievedChunk]) -> str:
        context = "\n\n".join(f"[{i + 1}] {chunk.text}" for i, chunk in enumerate(chunks))
        prompt = (
            "Answer only from the supplied context. Cite sources as [1], [2]. "
            "Be concise: use two to four sentences unless the question requires a list. "
            f"Answer in {LANGUAGE_NAMES.get(language, language)} ({language}) using its native "
            "script. If the context cannot answer the question, respond with exactly "
            "INSUFFICIENT_CONTEXT.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_completion_tokens": self.max_completion_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a grounded multilingual RAG assistant. Answer directly without revealing private reasoning.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if self.name == "groq":
            # RAG answers do not need hidden chain-of-thought. Disabling
            # reasoning prevents the model from spending the entire token
            # budget on reasoning and returning an empty final answer.
            payload["reasoning_effort"] = "none"
            payload["top_p"] = 0.8
        response = await self._http_client().post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
        if content == "INSUFFICIENT_CONTEXT":
            return refusal(language)
        if not content:
            raise RuntimeError(f"{self.name} returned an empty answer")
        return content


class MockProvider(GenerationProvider):
    name = "offline-extractive"

    async def generate(self, query: str, language: str, chunks: list[RetrievedChunk]) -> str:
        await asyncio.sleep(0)
        if not chunks:
            return refusal(language)
        prefixes = {
            "en": "Based on the retrieved passage:",
            "hi": "प्राप्त संदर्भ के अनुसार:",
            "ta": "பெறப்பட்ட ஆதாரத்தின்படி:",
            "te": "లభించిన ఆధారం ప్రకారం:",
            "bn": "প্রাপ্ত সূত্র অনুযায়ী:",
            "gu": "પ્રાપ્ત સંદર્ભ અનુસાર:",
            "mr": "प्राप्त संदर्भानुसार:",
            "kn": "ಪಡೆದ ಆಧಾರದ ಪ್ರಕಾರ:",
            "ml": "ലഭിച്ച തെളിവനുസരിച്ച്:",
            "pa": "ਪ੍ਰਾਪਤ ਸੰਦਰਭ ਅਨੁਸਾਰ:",
        }
        return f"{prefixes.get(language, prefixes['en'])} {chunks[0].text} [1]"


class ProviderRouter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.mock = MockProvider()
        self.providers = {
            "cerebras": OpenAICompatibleProvider(
                "cerebras",
                settings.cerebras_api_key,
                "https://api.cerebras.ai/v1",
                settings.cerebras_model,
                settings.request_timeout_seconds,
                settings.max_completion_tokens,
            ),
            "groq": OpenAICompatibleProvider(
                "groq",
                settings.groq_api_key,
                "https://api.groq.com/openai/v1",
                settings.groq_model,
                settings.request_timeout_seconds,
                settings.max_completion_tokens,
            ),
        }
        self._stt_client = httpx.AsyncClient(timeout=settings.request_timeout_seconds)
        self._answer_cache: OrderedDict[
            tuple[str, str, str, tuple[str, ...]], tuple[str, str]
        ] = OrderedDict()

    async def warmup(self) -> None:
        # These are metadata/root requests only: they establish DNS/TLS and
        # keep-alive connections without invoking a billed model endpoint.
        tasks = [
            provider.warmup()
            for provider in self.providers.values()
            if provider.api_key
        ]
        if self.settings.sarvam_api_key:
            tasks.append(
                self._stt_client.get(
                    "https://api.sarvam.ai/",
                    headers={"api-subscription-key": self.settings.sarvam_api_key},
                )
            )
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self) -> None:
        await asyncio.gather(
            *(provider.close() for provider in self.providers.values()),
            self._stt_client.aclose(),
        )

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> dict:
        return await transcribe_audio(
            audio,
            filename,
            content_type,
            self.settings,
            client=self._stt_client,
        )

    async def generate(
        self, query: str, language: str, chunks: list[RetrievedChunk], requested: str | None = None
    ) -> tuple[str, str]:
        if self.settings.is_offline:
            return await self.mock.generate(query, language, chunks), self.mock.name
        primary_name = requested or self.settings.llm_provider
        if not self.settings.llm_fallback_enabled and primary_name != self.settings.llm_provider:
            raise RuntimeError(
                f"Provider override is disabled; configured provider is {self.settings.llm_provider}"
            )
        cache_key = (
            _cache_text(query),
            language,
            primary_name,
            tuple(chunk.id for chunk in chunks),
        )
        if cached := self._answer_cache.get(cache_key):
            self._answer_cache.move_to_end(cache_key)
            return cached
        fallback_name = "groq" if primary_name == "cerebras" else "cerebras"
        provider_order = (
            (primary_name, fallback_name)
            if self.settings.llm_fallback_enabled
            else (primary_name,)
        )
        errors = []
        for name in provider_order:
            provider = self.providers[name]
            if not provider.api_key:
                continue
            try:
                answer = await provider.generate(query, language, chunks)
                result = (answer, name)
                self._answer_cache[cache_key] = result
                self._answer_cache.move_to_end(cache_key)
                if len(self._answer_cache) > 128:
                    self._answer_cache.popitem(last=False)
                return result
            except (httpx.HTTPError, TimeoutError, RuntimeError) as exc:
                errors.append(f"{name}: {exc}")
        detail = "; ".join(errors) or "no provider API key is configured"
        raise RuntimeError(f"Configured generation provider failed: {detail}")


async def transcribe_sarvam(
    audio: bytes,
    filename: str,
    content_type: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> dict:
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is required for transcription")
    if not audio:
        raise RuntimeError("No audio data was received")
    owned_client = client is None
    client = client or httpx.AsyncClient(timeout=settings.request_timeout_seconds)
    try:
        response = await client.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": settings.sarvam_api_key},
            files={"file": (Path(filename).name, audio, _canonical_content_type(content_type))},
            data={"model": settings.sarvam_stt_model, "mode": "transcribe"},
        )
        if response.is_error:
            try:
                detail = response.json().get("error", {}).get("message")
            except (ValueError, AttributeError):
                detail = None
            detail = detail or response.reason_phrase or "Unknown provider error"
            raise RuntimeError(f"Sarvam transcription failed (HTTP {response.status_code}): {detail}")
        return response.json()
    finally:
        if owned_client:
            await client.aclose()


async def transcribe_groq(
    audio: bytes,
    filename: str,
    content_type: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> dict:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is required for fallback transcription")
    owned_client = client is None
    client = client or httpx.AsyncClient(timeout=settings.request_timeout_seconds)
    try:
        response = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            files={"file": (Path(filename).name, audio, _canonical_content_type(content_type))},
            data={"model": settings.groq_stt_model, "response_format": "verbose_json"},
        )
        if response.is_error:
            try:
                detail = response.json().get("error", {}).get("message")
            except (ValueError, AttributeError):
                detail = None
            detail = detail or response.reason_phrase or "Unknown provider error"
            raise RuntimeError(f"Groq transcription failed (HTTP {response.status_code}): {detail}")
        return response.json()
    finally:
        if owned_client:
            await client.aclose()


async def transcribe_audio(
    audio: bytes,
    filename: str,
    content_type: str,
    settings: Settings,
    client: httpx.AsyncClient | None = None,
) -> dict:
    """Use required Sarvam STT first, then Groq Whisper's free-plan fallback."""
    errors: list[str] = []
    if settings.sarvam_api_key:
        try:
            result = await transcribe_sarvam(
                audio, filename, content_type, settings, client=client
            )
            return {**result, "transcription_provider": "sarvam"}
        except (RuntimeError, httpx.HTTPError) as exc:
            errors.append(str(exc))
    if settings.groq_api_key:
        try:
            result = await transcribe_groq(
                audio, filename, content_type, settings, client=client
            )
            return {**result, "transcription_provider": "groq-whisper"}
        except (RuntimeError, httpx.HTTPError) as exc:
            errors.append(str(exc))
    detail = "; ".join(errors) or "No transcription provider API key is configured"
    raise RuntimeError(f"Transcription failed: {detail}")


def _canonical_content_type(content_type: str) -> str:
    """Remove browser codec parameters unsupported by Sarvam's MIME allowlist."""
    return content_type.partition(";")[0].strip().lower() or "application/octet-stream"


def _cache_text(text: str) -> str:
    """Make repeated voice transcripts insensitive to punctuation/spacing."""
    return " ".join(re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE))


def refusal(language: str) -> str:
    return {
        "en": "I can’t answer because the retrieved corpus does not contain sufficient grounded context.",
        "hi": "मैं उत्तर नहीं दे सकता क्योंकि प्राप्त सामग्री में पर्याप्त प्रमाणित संदर्भ नहीं है।",
        "ta": "பெறப்பட்ட தொகுப்பில் போதுமான ஆதாரம் இல்லாததால் பதிலளிக்க முடியாது.",
        "te": "లభించిన సమాచారంలో తగిన ఆధారం లేకపోవడంతో సమాధానం ఇవ్వలేను.",
        "bn": "প্রাপ্ত তথ্যভাণ্ডারে যথেষ্ট নির্ভরযোগ্য প্রসঙ্গ না থাকায় উত্তর দিতে পারছি না।",
        "gu": "પ્રાપ્ત માહિતીમાં પૂરતો આધાર ન હોવાથી હું જવાબ આપી શકતો નથી.",
        "mr": "प्राप्त माहितीमध्ये पुरेसा आधार नसल्यामुळे मी उत्तर देऊ शकत नाही.",
        "kn": "ಪಡೆದ ಮಾಹಿತಿಯಲ್ಲಿ ಸಾಕಷ್ಟು ಆಧಾರವಿಲ್ಲದ ಕಾರಣ ನಾನು ಉತ್ತರಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ.",
        "ml": "ലഭിച്ച വിവരങ്ങളിൽ മതിയായ തെളിവില്ലാത്തതിനാൽ എനിക്ക് ഉത്തരം നൽകാനാവില്ല.",
        "pa": "ਪ੍ਰਾਪਤ ਜਾਣਕਾਰੀ ਵਿੱਚ ਕਾਫ਼ੀ ਆਧਾਰ ਨਾ ਹੋਣ ਕਰਕੇ ਮੈਂ ਜਵਾਬ ਨਹੀਂ ਦੇ ਸਕਦਾ।",
    }.get(language, "Insufficient grounded context.")
