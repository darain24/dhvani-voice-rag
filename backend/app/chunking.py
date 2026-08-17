from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from .schemas import Chunk


@dataclass(frozen=True)
class Passage:
    passage_id: str
    text: str
    language: str
    is_relevant: bool | None = None


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text.strip())


def fixed_size(
    passages: Iterable[Passage], size: int = 256, overlap: int = 38, strategy: str = "fixed"
) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = max(1, size - overlap)
    for passage in passages:
        words = _words(passage.text)
        for position, start in enumerate(range(0, len(words), step)):
            text = " ".join(words[start : start + size])
            if text:
                chunks.append(_chunk(passage, position, text, strategy))
            if start + size >= len(words):
                break
    return chunks


def passage_native(passages: Iterable[Passage]) -> list[Chunk]:
    return [_chunk(p, 0, p.text.strip(), "native") for p in passages if p.text.strip()]


def metadata_aware(passages: Iterable[Passage], size: int = 220, overlap: int = 32) -> list[Chunk]:
    # Metadata is represented structurally on Chunk rather than prefixed into text.
    return fixed_size(passages, size=size, overlap=overlap, strategy="metadata")


def semantic(
    passages: Iterable[Passage],
    encoder: Callable[[list[str]], np.ndarray],
    breakpoint: float = 0.58,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for passage in passages:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", passage.text) if s.strip()]
        if len(sentences) < 2:
            chunks.append(_chunk(passage, 0, passage.text, "semantic"))
            continue
        embeddings = encoder(sentences)
        groups: list[list[str]] = [[sentences[0]]]
        for index in range(1, len(sentences)):
            a, b = embeddings[index - 1], embeddings[index]
            similarity = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            if similarity < breakpoint:
                groups.append([])
            groups[-1].append(sentences[index])
        chunks.extend(
            _chunk(passage, i, " ".join(group), "semantic") for i, group in enumerate(groups)
        )
    return chunks


def chunk_passages(
    passages: Iterable[Passage],
    strategy: str,
    encoder: Callable[[list[str]], np.ndarray] | None = None,
) -> list[Chunk]:
    strategies = {
        "fixed": lambda: fixed_size(passages),
        "native": lambda: passage_native(passages),
        "metadata": lambda: metadata_aware(passages),
        "semantic": lambda: semantic(passages, encoder or hash_encode),
    }
    if strategy not in strategies:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    return strategies[strategy]()


def hash_encode(texts: list[str], dimensions: int = 384) -> np.ndarray:
    """Deterministic dependency-light encoder used only for offline tests."""
    matrix = np.zeros((len(texts), dimensions), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE):
            matrix[row, hash(token) % dimensions] += 1
        norm = np.linalg.norm(matrix[row])
        if norm:
            matrix[row] /= norm
    return matrix


def _chunk(passage: Passage, position: int, text: str, strategy: str) -> Chunk:
    return Chunk(
        id=f"{passage.language}:{passage.passage_id}:{strategy}:{position}",
        text=text,
        language=passage.language,
        source_passage_id=passage.passage_id,
        position=position,
        is_relevant=passage.is_relevant,
    )
