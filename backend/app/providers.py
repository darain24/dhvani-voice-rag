from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from .config import Settings
from .schemas import RetrievedChunk


class GenerationProvider(ABC):
    name: str

    @abstractmethod
    async def generate(self, query: str, language: str, chunks: list[RetrievedChunk]) -> str: ...


class OpenAICompatibleProvider(GenerationProvider):
    def __init__(self, name: str, api_key: str, base_url: str, model: str, timeout: float):
        self.name, self.api_key, self.base_url, self.model = name, api_key, base_url, model
        self.timeout = timeout

    async def generate(self, query: str, language: str, chunks: list[RetrievedChunk]) -> str:
        context = "\n\n".join(f"[{i + 1}] {chunk.text}" for i, chunk in enumerate(chunks))
        prompt = (
            "Answer only from the supplied context. Cite sources as [1], [2]. "
            f"Answer in language code {language}. If context is insufficient, say so.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"
        )
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "temperature": 0.1,
                    "max_completion_tokens": 500,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a grounded multilingual RAG assistant.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()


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
            ),
            "groq": OpenAICompatibleProvider(
                "groq",
                settings.groq_api_key,
                "https://api.groq.com/openai/v1",
                settings.groq_model,
                settings.request_timeout_seconds,
            ),
        }

    async def generate(
        self, query: str, language: str, chunks: list[RetrievedChunk], requested: str | None = None
    ) -> tuple[str, str]:
        if self.settings.is_offline:
            return await self.mock.generate(query, language, chunks), self.mock.name
        primary_name = requested or self.settings.llm_provider
        fallback_name = "groq" if primary_name == "cerebras" else "cerebras"
        for name in (primary_name, fallback_name):
            provider = self.providers[name]
            if not provider.api_key:
                continue
            try:
                return await provider.generate(query, language, chunks), name
            except (httpx.HTTPError, TimeoutError):
                continue
        raise RuntimeError("Both configured generation providers failed")


async def transcribe_sarvam(
    audio: bytes, filename: str, content_type: str, settings: Settings
) -> dict:
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is required for transcription")
    async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
        response = await client.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": settings.sarvam_api_key},
            files={"file": (Path(filename).name, audio, content_type)},
            data={"model": settings.sarvam_stt_model, "mode": "transcribe"},
        )
        response.raise_for_status()
        return response.json()


def refusal(language: str) -> str:
    return {
        "en": "I can’t answer because the retrieved corpus does not contain sufficient grounded context.",
        "hi": "मैं उत्तर नहीं दे सकता क्योंकि प्राप्त सामग्री में पर्याप्त प्रमाणित संदर्भ नहीं है।",
        "ta": "பெறப்பட்ட தொகுப்பில் போதுமான ஆதாரம் இல்லாததால் பதிலளிக்க முடியாது.",
        "te": "లభించిన సమాచారంలో తగిన ఆధారం లేకపోవడంతో సమాధానం ఇవ్వలేను.",
        "bn": "প্রাপ্ত তথ্যভাণ্ডারে যথেষ্ট নির্ভরযোগ্য প্রসঙ্গ না থাকায় উত্তর দিতে পারছি না।",
    }.get(language, "Insufficient grounded context.")
